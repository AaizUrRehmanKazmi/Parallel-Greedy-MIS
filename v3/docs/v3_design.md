# V3 Design Document: Phase-Parallel Greedy MIS with TAS-Tree Wake-Up

**Owner:** Member 2 (V3 Specialist)  
**Team:** Team Deadlock — Parallel and Distributed Computing (CS3006, Section D)  
**Reference:** Z. Shen, Z. Wan, Y. Gu, and Y. Sun, *"Many Sequential Iterative Algorithms Can Be Parallel and (Nearly) Work-efficient,"* ACM SPAA 2022 (Paper 42, Section 5.3 & Fig. 4).

---

## 1. Problem & Priority Model

Given an undirected simple graph $G = (V, E)$ in symmetric CSR format (no self-loops, no duplicate edges) and a distinct priority rank `prio[v]` for each vertex $v \in \{0, \dots, n-1\}$ (smaller rank = higher priority):

- Every undirected edge $\{u, v\} \in E$ induces a **directed dependency** from the higher-priority vertex to the lower-priority vertex:
  - If $\text{prio}[u] < \text{prio}[v]$, then $u$ is a **blocker** of $v$ ($u \in B(v)$), and $v$ is a **dependent** of $u$ ($v \in D(u)$).
- The sequential greedy MIS algorithm visits vertices in increasing order of `prio[v]`:
  - $v$ enters the MIS (`IN_MIS`) iff **no** blocker $u \in B(v)$ entered the MIS.
  - Otherwise, $v$ is `EXCLUDED`.
- Because `prio` is a total order, the greedy MIS is **unique**. Any valid parallel execution must produce the exact same MIS as sequential V1.

---

## 2. Why TAS Trees? (Type 2 Wake-Up vs. Naive Rescan & Atomic Counters)

- **V2 (Rescanning):** Re-scans unresolved vertices/edges every round, incurring $O(D \cdot m)$ work on adversarial dependency chains (where $D$ is dependency depth).
- **V4 (Atomic Dependency Counter):** Each vertex $v$ holds one shared atomic counter `deg[v]` initialized to $|B(v)|$. Every `EXCLUDED` blocker executes `fetch_sub(1)`. For a vertex with large in-degree $|B(v)|$, all $|B(v)|$ blockers contend on a single cache line.
- **V3 (TAS-Tree Wake-Up, Type 2):** Replaces each vertex's single contended counter with a **padded binary Test-And-Set (TAS) tree** of `std::atomic<uint8_t>` flags stored in a heap-style array:
  - Each blocker $u \in B(v)$ maps to a **unique leaf** in $v$'s TAS tree via a prebuilt **reverse-edge index**.
  - When a blocker finishes as `EXCLUDED`, it sets its leaf in $v$'s tree and walks toward the root only as long as its sibling is already `1`.
  - Contention at any node is bounded to **at most 2 threads** (left and right subtrees), reducing hotspot contention on high in-degree vertices and matching the paper's Type 2 work-efficient wake-up design.

---

## 3. Data Structures

### 3.1 Directed Dependent CSR + Reverse-Edge Index
For each vertex $u$, we store only its **dependents** $D(u) = \{v \in N(u) : \text{prio}[v] > \text{prio}[u]\}$:
- `out_ptr[0..n]`: CSR row offsets for dependents ($|D(u)| = \text{out\_ptr}[u+1] - \text{out\_ptr}[u]$).
- `out_col[0..m-1]`: dependent vertex IDs $v \in D(u)$.
- `out_leaf[0..m-1]`: **reverse-edge index** — the exact global index in `tas_trees` of the leaf assigned to blocker $u$ inside dependent $v$'s TAS tree.

### 3.2 Padded Heap-Style TAS Tree
For each vertex $v$ with $k = |B(v)| > 0$:
1. Let $L = 2^{\lceil \log_2 k \rceil}$ (`next_pow2(k)`), so $L \ge k$ is a power of 2 ($L = 1$ when $k = 1$).
2. Allocate $2L$ 1-byte `std::atomic<uint8_t>` slots in a contiguous flat array `tas_trees` starting at `tas_offset[v]` (1-indexed within the tree: root = `1`, leaves = `[L, 2L - 1]`, unused slot `0`).
3. **Leaf initialization:**
   - Real blocker leaves `L + 0 .. L + k - 1` are initialized to `0`.
   - **Padding leaves** `L + k .. 2L - 1` are initialized to `1`.
4. **Bottom-up internal node initialization:**
   - For `i = L - 1` down to `1`: `tree[i] = tree[2*i] & tree[2*i + 1]`.
   - *Why this is essential:* If $k = 5$ ($L = 8$), leaves `13, 14, 15` are padding `1`s. Internal node `7` (parent of `14` and `15`) has two padding children and will never be visited from below; setting `tree[7] = tree[14] & tree[15] = 1` ensures a blocker reaching node `6` sees sibling `7 == 1` and climbs to `3`.

---

## 4. Wake-Up Routine & Concurrency Correctness

### 4.1 Vertex Status & Atomic Guard
Each vertex $v$ has `status[v]`: `0 = UNKNOWN`, `1 = IN_MIS`, `2 = EXCLUDED`.

- **When a blocker $u$ finishes as `IN_MIS`:**
  For each $v \in D(u)$, $u$ does **not** climb $v$'s TAS tree; instead it directly guards and claims $v$:
  ```cpp
  uint8_t expected = UNKNOWN;
  if (status[v].compare_exchange_strong(expected, EXCLUDED, std::memory_order_acq_rel)) {
      enqueue_for_notification(v); // only the single winner notifies D(v)
  }
  ```
- **When a blocker $u$ finishes as `EXCLUDED`:**
  For each $(v, \text{leaf}) \in D(u)$:
  1. **Fast status check:** If `status[v].load(std::memory_order_acquire) == EXCLUDED`, skip climbing $v$'s TAS tree (an `IN_MIS` blocker already claimed `v` and is notifying $D(v)$).
  2. **Climb $v$'s TAS tree** starting at `idx = leaf`:
     ```cpp
     while (true) {
         uint8_t prev = tree[idx].exchange(1, std::memory_order_seq_cst);
         if (prev != 0) break; // lost race at internal node idx; winner handles parent
         if (idx == 1) {
             // All k blockers of v finished as EXCLUDED!
             uint8_t expected = UNKNOWN;
             if (status[v].compare_exchange_strong(expected, IN_MIS, std::memory_order_acq_rel)) {
                 enqueue_for_notification(v);
             }
             break;
         }
         if (tree[idx ^ 1].load(std::memory_order_seq_cst) == 0) break; // wait for sibling
         idx >>= 1;
     }
     ```
- **Why `memory_order_seq_cst` is required on `exchange` + sibling `load`:**
  Under weaker memory orders, two threads arriving simultaneously at sibling nodes `2p` and `2p+1` could each write `1` and both read `0` for their sibling (classic store-buffering), causing a lost wake-up. With `seq_cst`, at least one thread is guaranteed to observe the other's `1` and climb to `p`; if both observe `1`, `tree[p].exchange(1, seq_cst)` lets exactly one (`prev == 0`) continue and forces the second (`prev == 1`) to stop.
- **Why each vertex notifies at most once:**
  `status[v]` transitions out of `UNKNOWN` via a single successful `compare_exchange_strong`, and only the winning thread pushes $v$ into the notification frontier.

---

## 5. Adapting Binary-Forking to OpenMP

In the paper's binary-forking model, both vertex wake-ups and large neighbor loops fork recursively. In OpenMP, recursive `#pragma omp task` per edge incurs high runtime overhead. We adapt it with a **phase-parallel explicit worklist with chunked adjacency tasks**:

1. **Initial round:** In parallel, every vertex $v$ with $|B(v)| = 0$ is marked `IN_MIS` and (if $|D(v)| > 0$) pushed onto `frontier`.
2. **Frontier loop (`while (!frontier.empty())`):**
   - Increment `stats.rounds`.
   - Each work item in `frontier` is a range `(u, begin_edge, end_edge)` over $D(u)$.
   - High-out-degree vertices ($|D(u)| > \text{CHUNK\_SIZE}$, e.g. `512`) are split into multiple `(u, b, e)` chunks when pushed to `next_frontier`, preserving parallelism across hub adjacency lists without OpenMP task recursion.
   - `#pragma omp parallel` executes work items dynamically (`schedule(dynamic, 16)`), accumulating newly decided dependents into thread-local buffers and per-thread `edge_exams` counters, then flattening `next_frontier` at the round barrier.

---

## 6. Worked 14-Vertex Hand Trace (Section 5.3 Mechanics)

> **Note:** Paper 42's PDF was not attached to this workspace, so the 14-vertex graph below is an explicit, self-contained 14-vertex worked example constructed to trace every mechanism of Section 5.3 (root selection, immediate `IN_MIS` exclusion, padded TAS-tree climbing, and internal-node pre-initialization). Compare the same trace table format against Fig. 4 in your copy of Paper 42.

### Graph & Priorities ($n = 14$, vertices `0..13`, `prio[v] = v` so smaller ID = higher priority)
Edges (directed from smaller ID to larger ID):
- `0 -> {3, 4, 7}`
- `1 -> {4, 5}`
- `2 -> {5, 6}`
- `3 -> {7, 8}`
- `4 -> {7, 9, 10}`
- `5 -> {9, 11}`
- `6 -> {11, 12}`
- `7 -> {10, 13}`
- `8 -> {13}`
- `9 -> {12, 13}`
- `10 -> {13}`
- `11 -> {12}`

### Step 0: Blocker Counts & Padded TAS Trees
- `in_deg == 0` (initial roots): `{0, 1, 2}`
- Focus on vertex `13` (blockers `B(13) = {7, 8, 9, 10}`, $k = 4, L = 4$, leaves `4..7` all `0`, no padding) and vertex `7` (blockers `B(7) = {0, 3, 4}`, $k = 3, L = 4$, leaves `4,5,6 = 0`, padding leaf `7 = 1`, internal nodes `1..3 = 0`):
- Focus on a $k=5$ node if present, or vertex `7` ($k=3, L=4$):
  - `tas_7`: `[unused, n1=0, n2=0, n3=0, L4(from 0)=0, L5(from 3)=0, L6(from 4)=0, L7(pad)=1]`

### Round-by-Round Trace
- **Round 0 (Init):**
  - `0, 1, 2` have $k = 0 \implies$ `status = IN_MIS`.
  - `frontier = [0, 1, 2]`.
- **Round 1 (Expand `0, 1, 2`, all `IN_MIS`):**
  - `0` excludes `3, 4, 7` via `CAS(UNKNOWN -> EXCLUDED)`.
  - `1` excludes `5` (and loses CAS on `4` to `0`, so `1` does **not** re-enqueue `4`).
  - `2` excludes `6` (and loses CAS on `5` to `1`).
  - Notice `7` was already excluded directly by `0` without touching `tas_7`!
  - `next_frontier = [3, 4, 5, 6, 7]` (all `EXCLUDED`).
- **Round 2 (Expand `3, 4, 5, 6, 7`, all `EXCLUDED`):**
  - `3` (`EXCLUDED`) checks `7` (sees `EXCLUDED`, skips `tas_7`), climbs `tas_8` ($k=1, L=1$, root `1`): `8` has `in_deg=1`, leaf `1` reaches root $\implies$ `8` becomes `IN_MIS`!
  - `4` (`EXCLUDED`) checks `7` (skips), climbs `tas_9` (from `4`, leaf `2` of $k=2, L=2$), climbs `tas_10` (from `4`, leaf `2` of $k=2, L=2$).
  - `5` (`EXCLUDED`) climbs `tas_9` (leaf `3` of $k=2, L=2$). Suppose `4` and `5` both arrive at `tas_9`: the second thread sees sibling `== 1`, climbs to root `1` of `tas_9`, wins `CAS(UNKNOWN -> IN_MIS)` $\implies$ `9` becomes `IN_MIS`!
  - `5` climbs `tas_11` (leaf `2` of $k=2, L=2$); `6` climbs `tas_11` (leaf `3` of $k=2, L=2$) $\implies$ `11` becomes `IN_MIS`!
  - `6` climbs `tas_12` (leaf `2` of $k=3, L=4$, where `tas_12[7] = 1` padding).
  - `7` (`EXCLUDED`) climbs `tas_10` (leaf `3`) $\implies$ `10` becomes `IN_MIS`!
  - `7` climbs `tas_13` (leaf `4` of $k=4, L=4$).
  - `next_frontier = [8, 9, 10, 11]` (all `IN_MIS`).
- **Round 3 (Expand `8, 9, 10, 11`, all `IN_MIS`):**
  - `8, 9, 10` try `CAS(UNKNOWN -> EXCLUDED)` on `13`: exactly one wins $\implies$ `13` becomes `EXCLUDED`.
  - `9, 11` try `CAS(UNKNOWN -> EXCLUDED)` on `12`: exactly one wins $\implies$ `12` becomes `EXCLUDED`.
  - `next_frontier = [12, 13]` (both `EXCLUDED`, $d^+ = 0$, so nothing pushed).
- **Done!** `IN_MIS = {0, 1, 2, 8, 9, 10, 11}`, `EXCLUDED = {3, 4, 5, 6, 7, 12, 13}` — independent, maximal, and identical to sequential greedy V1.
