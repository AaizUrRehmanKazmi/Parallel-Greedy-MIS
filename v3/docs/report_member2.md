# Report Sections — Member 2 (V3 Specialist)

**Course:** Parallel and Distributed Computing (CS3006), Section D  
**Team:** Team Deadlock  
**Member 2 Ownership:** Section 2 (Background), Section 3 (V3 Implementation), Section 6 (Discussion — V3 & TAS-Tree vs. Atomic Counter), References

---

## 2. Background

### 2.1 Greedy MIS and Dependence Depth
The sequential greedy Maximal Independent Set (MIS) algorithm assigns each vertex $v \in V$ a distinct priority rank $\text{prio}[v]$ (smaller rank indicates higher priority) and iterates through vertices in increasing rank order: $v$ is added to the MIS (`IN_MIS`) if and only if none of its higher-priority neighbors $u \in B(v) = \{u \in N(v) : \text{prio}[u] < \text{prio}[v]\}$ entered the MIS; otherwise $v$ is `EXCLUDED`. Because the priority ranks form a total order, the resulting MIS is uniquely determined.

Although greedy MIS appears inherently sequential, orienting every edge $\{u, v\}$ from the higher-priority endpoint to the lower-priority endpoint yields a directed acyclic dependency graph (DAG). Blelloch, Fineman, and Shun (SPAA 2012) proved that under a uniformly random priority permutation, the longest dependency path (dependence depth $D$) in any $n$-vertex graph is $O(\log^2 n)$ with high probability, whereas adversarial priority orders (e.g., monotonically ordered paths) can induce $D = \Theta(n)$.

### 2.2 The Phase-Parallel Framework (Shen, Wan, Gu, Sun, SPAA 2022)
Shen, Wan, Gu, and Sun (*"Many Sequential Iterative Algorithms Can Be Parallel and (Nearly) Work-efficient"*, SPAA 2022) generalize parallelization of sequential iterative algorithms via the **phase-parallel framework**, which groups operations according to their dependency depth/rank in the dependence DAG so that independent items at the same frontier execute concurrently while preserving exact sequential semantics, work-efficiency, and shallow span ($\tilde{O}(D)$).

Within this framework, the paper distinguishes two algorithmic strategies:
- **Type 1 (Range-Query Based):** Extracts all ready objects of the same rank or phase simultaneously via range queries or parallel search structures without evaluating every individual dependency edge (applied to problems such as activity selection, unlimited knapsack, Dijkstra's algorithm, and Huffman tree construction).
- **Type 2 (Asynchronous Wake-Up):** Keeps each dependent object dormant until the *final* prerequisite object it depends on finishes execution, at which point that finishing prerequisite wakes up the dependent object (applied to problems such as greedy MIS, longest increasing subsequence, and activity selection).

### 2.3 Test-and-Set (TAS) Trees
In naive round-based parallel greedy MIS (our **V2** baseline), unresolved vertices re-scan their neighborhoods each round, causing $O(D \cdot m)$ work when $D$ is large. Replacing rescanning with an asynchronous wake-up mechanism reduces total edge examinations to $O(m)$, but a single shared atomic counter per vertex (our **V4** baseline) can serialize all $k = |B(v)|$ incoming notifications on one cache line for high-in-degree vertices.

To avoid single-counter contention while remaining work-efficient, Shen et al. (Section 5.3) introduce a **Test-and-Set (TAS) tree** per vertex $v$ with $k = |B(v)|$ blockers:
- Each blocker $u \in B(v)$ is mapped to a unique leaf of a binary tree of `test-and-set` bits.
- When an `EXCLUDED` blocker finishes, it sets its assigned leaf and walks toward the root only while its sibling node is already set.
- Because at most two child subtrees meet at any internal node, hardware/cache-line contention at every node in the tree is bounded to at most 2 concurrent threads, and at most one thread reaches the root to trigger $v$'s wake-up.

---

## 3. Implementation of V3 (TAS-Tree Wake-Up)

*(Note for editor Member 3: merge this subsection alongside V4 in Section 3 of the final combined report.)*

Our V3 implementation (`src/v3_tas_tree.cpp`) translates the Section 5.3 TAS-tree wake-up design into C++17 with OpenMP under the shared team interface (`CSRGraph`, distinct `prio`, `num_threads`, `Stats`, returning a `0/1` MIS mask).

### 3.1 Directed Dependent CSR and Reverse-Edge Index
From the symmetric CSR input (`row_ptr`, `col_idx`), V3 performs a parallel pass over all $v \in [0, n)$ to count `in_deg[v]` ($|B(v)|$) and `out_deg[v]` ($|D(v)|$). Prefix sums produce:
- `out_ptr[0..n]` and `out_col[0..m-1]`: a directed CSR storing only outgoing dependents $D(u)$ per vertex $u$.
- `out_leaf[0..m-1]`: the **reverse-edge index**, storing the exact leaf position of blocker $u$ inside dependent $v$'s TAS tree.

Each directed edge $(u \to v)$ is placed into $u$'s outgoing slice using an atomic write cursor `out_write_pos[u]` during the parallel scan over $v$, which requires no locks and does not assume sorted CSR adjacency lists.

### 3.2 Padded Heap-Style TAS Trees
For every vertex $v$ with $k = \text{in\_deg}[v] > 0$, we round up to $L = 2^{\lceil \log_2 k \rceil}$ leaves and allocate $2L$ 1-byte `std::atomic<uint8_t>` entries inside a single contiguous flat array `tas_trees` (1-indexed within each vertex's slice: root at `1`, leaves at `[L, 2L - 1]`):
1. Real blocker leaves `L .. L + k - 1` are initialized to `0`.
2. **Padding leaves** `L + k .. 2L - 1` are initialized to `1`.
3. **Bottom-up internal initialization:** For `i = L - 1` down to `1`, we set `tree[i] = tree[2*i] & tree[2*i + 1]`. This guarantees that internal subtrees composed solely of padding leaves are pre-marked `1`, preventing a blocker in an adjacent real subtree from stalling below the root.

### 3.3 Wake-Up Routine and Atomic Notification Guard
Each vertex maintains an atomic state `status[v]` initialized to `UNKNOWN` (`0`) if `in_deg[v] > 0`, or `IN_MIS` (`1`) if `in_deg[v] == 0`:
- **When $u$ is `IN_MIS`:** Every dependent $v \in D(u)$ must be excluded immediately without waiting for $v$'s other blockers. After a fast relaxed check `status[v] == EXCLUDED` to avoid unnecessary cache invalidations, $u$ executes `status[v].compare_exchange_strong(UNKNOWN, EXCLUDED, memory_order_acq_rel)`. Only the unique winning thread enqueues $v$ to notify $D(v)$.
- **When $u$ is `EXCLUDED`:** For each $(v, \text{leaf}) \in D(u)$, $u$ first checks if `status[v].load(memory_order_acquire) == EXCLUDED` (skipping the TAS tree if an `IN_MIS` blocker already claimed $v$). Otherwise, $u$ climbs $v$'s TAS tree via `climb_tas_tree`:
  1. `prev = tree[idx].exchange(1, std::memory_order_seq_cst)` — if `prev != 0`, another thread already claimed `idx` and this thread stops immediately.
  2. If `idx == 1`, all $k$ blockers finished as `EXCLUDED`; $u$ attempts `status[v].compare_exchange_strong(UNKNOWN, IN_MIS, memory_order_acq_rel)` and, on success, enqueues $v$.
  3. Otherwise, $u$ reads sibling `tree[idx ^ 1].load(std::memory_order_seq_cst)`; if `0`, it stops (the sibling's thread will climb later), and if `1`, it advances `idx >>= 1`.

Using `memory_order_seq_cst` on the `exchange` and sibling `load` prevents store-buffering races where two concurrent siblings could both write `1` and both read `0`. The single `compare_exchange_strong` guard on `status[v]` guarantees every vertex transitions out of `UNKNOWN` and notifies its dependents **at most once**.

### 3.4 Adapting Binary-Forking to OpenMP and Performance Tuning
Paper 42 formulates wake-up parallelism in the binary-forking model. Directly mapping each edge/vertex wake-up to recursive `#pragma omp task` spawns excessive task-management overhead on fine-grained graph traversals. Instead, we implement a **phase-parallel explicit worklist** of `(u, begin_edge, end_edge)` chunks:
1. **Hub edge chunking:** Vertices with $|D(v)| > 512$ are split into 512-edge `WorkChunk`s so a single high-out-degree vertex still saturates all OpenMP threads (`schedule(dynamic, 8)`).
2. **Per-thread buffers & counters:** Threads append newly decided vertices to thread-local worklists and accumulate `edge_exams` via OpenMP reductions before merging between rounds.
3. **Adaptive sequential fast-path (Day 3 tuning):** Initial benchmarking on an adversarial 2,000-vertex path (`1,999` rounds, `1` active edge per round) exposed severe OpenMP fork/barrier overhead (`64.831 ms` at 1 thread and `994.117 ms` at 8 threads on our 4-logical-core test machine). Adding a threshold check—running a round sequentially without spawning `#pragma omp parallel` whenever `num_threads == 1 || (frontier.size() < 32 && frontier_edges < 2048)`—eliminated the barrier bottleneck, reducing the 2,000-vertex adversarial path median runtime to **`0.248 ms` (1 thread) and `0.224 ms` (8 threads)** while preserving multi-thread speedups on large frontiers.

---

## 6. Discussion (Member 2 Contribution)

*(Note for editor Member 3: combine with your V1/V2/V4 measured plots and tables from the final laptop runs.)*

### 6.1 Theory vs. Practice
In theory, Type 2 TAS-tree wake-up achieves work-efficiency ($O(m)$ edge examinations vs. $O(D \cdot m)$ for V2 rescanning) and shallow span ($\tilde{O}(D)$). In practice on shared-memory CPUs, three constant-factor effects govern observed runtime:
1. **Setup vs. wake-up trade-off:** V3 pays an upfront $O(m)$ preprocessing cost to build `out_ptr`/`out_col`/`out_leaf` and initialize `tas_trees` ($\sum_v 2L_v < 4m$ bytes). On graphs with very low dependence depth (e.g., random-order paths where V2 finishes in ~6 rounds), V2 avoids building auxiliary structures; on deep-dependency graphs (e.g., adversarial paths or long chains), V3's $O(m)$ total edge examinations (`edge_exams = m` directed checks) avoid V2's $O(D \cdot m)$ rescan blowup.
2. **Synchronization granularity:** OpenMP parallel-region barriers dominate runtime whenever frontier width drops below ~32 items, making adaptive sequential fallback essential for long-tail rounds.
3. **Memory-order cost:** `seq_cst` tree-climbing exchanges issue locked atomic instructions (`xchg`) along up to $O(\log k)$ tree levels per edge on `EXCLUDED` vertices, whereas `IN_MIS` vertices pay only one `acq_rel` CAS per undecided dependent.

### 6.2 TAS Tree (V3) vs. Atomic Counter (V4)
- **V4 (Atomic Counter):** Requires only $4n$ bytes of counter memory (one `int` per vertex) and 1 atomic `fetch_sub` per `EXCLUDED` blocker, with zero reverse-edge index or tree-allocation overhead. However, all $k$ blockers of a high-in-degree hub contend on the same 64-byte cache line.
- **V3 (TAS Tree):** Trades higher memory footprint ($< 4m$ bytes for TAS trees plus $O(m)$ reverse-edge indices) and up to $\lceil \log_2 k \rceil$ tree steps for **bounded 2-thread contention per internal tree node**.
- **Break-Even Behavior:**
  - *Low-degree / sparse uniform graphs (e.g., Grid, Path, sparse Erdos-Renyi):* Vertex in-degrees $k$ are small ($k \le 4$–$16$), so V4 has minimal counter contention and lower setup/memory-traffic overhead than V3.
  - *Skewed / high-in-degree graphs (e.g., R-MAT, `web-Google`, `LiveJournal` hubs):* When many `EXCLUDED` blockers simultaneously notify a hub, V3's binary tree distributes cache-line traffic across $L$ leaves, while V3's fast `status[v] == EXCLUDED` pre-check also prunes redundant tree climbs once any blocker enters `IN_MIS`.
  - `[INSERT FINAL TEAM CSV COMPARISON NUMBERS FROM MEMBER 1 & 3 FOR V1/V2/V3/V4 HERE]`

---

## References

1. **Zheqi Shen, Zijin Wan, Yan Gu, and Yihan Sun.** *"Many Sequential Iterative Algorithms Can Be Parallel and (Nearly) Work-efficient."* Proceedings of the 34th ACM Symposium on Parallelism in Algorithms and Architectures (SPAA '22), 2022.
2. **Guy E. Blelloch, Jeremy T. Fineman, and Julian Shun.** *"Greedy Sequential Maximal Independent Set and Matching are Parallel on Average."* Proceedings of the 24th ACM Symposium on Parallelism in Algorithms and Architectures (SPAA '12), 2012 (arXiv:1202.3205).
