# Slide Outline & Speaker Notes — Member 2 (V3 TAS-Tree Wake-Up)

---

## Slide 1: Background — Paper 42 & the Phase-Parallel Framework
**Bullets:**
- **Paper:** Shen, Wan, Gu, Sun (SPAA 2022) — *"Many Sequential Iterative Algorithms Can Be Parallel and (Nearly) Work-efficient"*
- **Greedy MIS as a DAG:** Distinct priorities orient edges from blocker (`prio[u] < prio[v]`) to dependent (`prio[v] > prio[u]`)
- **Two Parallelization Types:**
  - **Type 1 (Range Queries):** Batch-extract ready elements of equal rank (e.g., activity selection, Dijkstra)
  - **Type 2 (Wake-Up):** Sleep until the *last* dependency finishes, then wake up (e.g., Greedy MIS, LIS)
- **Why Type 2?** Avoids V2's $O(D \cdot m)$ rescanning work; achieves $O(m)$ work with $\tilde{O}(D)$ span

**Speaker Notes:** Explain that sequential greedy MIS is deterministic for a fixed priority order, and the dependency DAG depth $D$ is $O(\log^2 n)$ for random priorities (Blelloch et al., SPAA 2012) but $O(n)$ on adversarial chains. Type 2 wake-up only touches each edge once.

---

## Slide 2: V3 Architecture — Reverse-Edge Index & Padded TAS Trees
**Bullets:**
- **Reverse-Edge Index (`out_col`, `out_leaf`):** Maps each directed edge $(u \to v)$ directly to blocker $u$'s unique leaf in $v$'s tree
- **Padded Heap-Style TAS Tree:**
  - For $k = |B(v)|$ blockers, allocate $L = 2^{\lceil \log_2 k \rceil}$ leaves (`2L` 1-byte atomics)
  - Real leaves `L .. L+k-1` initialized to `0`; padding leaves `L+k .. 2L-1` initialized to `1`
  - **Bottom-up init:** `tree[i] = tree[2i] & tree[2i+1]` propagates all-padding `1`s upward
- **Why TAS Tree vs. Atomic Counter (V4)?** Caps contention at any internal node to **2 threads** instead of all $k$ threads hitting one cache line

**Speaker Notes:** Walk through a $k=5$ ($L=8$) example showing why bottom-up `tree[7] = tree[14] & tree[15] = 1` is required so blockers climbing from leaf 12 don't stall at node 6.

---

## Slide 3: Wake-Up Routine & Concurrency Safety
**Bullets:**
- **Two Wake-Up Paths:**
  - Blocker $u$ is `IN_MIS` $\implies$ immediately exclude $v$ via `CAS(UNKNOWN -> EXCLUDED)` (skip TAS tree)
  - Blocker $u$ is `EXCLUDED` $\implies$ fast-check `status[v] != EXCLUDED`, then climb $v$'s TAS tree
- **TAS Tree Climb:**
  - `exchange(1, seq_cst)` at current node; stop if old value $\ne 0$
  - Stop if sibling `load(seq_cst) == 0`; climb to `idx >> 1` if sibling `== 1`
  - Winner at root (`idx == 1`) runs `CAS(UNKNOWN -> IN_MIS)`
- **Atomic Status Guard:** Single `compare_exchange_strong` guarantees each vertex transitions and notifies its dependents **at most once**

**Speaker Notes:** Emphasize why `seq_cst` is needed on the tree `exchange` + sibling `load` (prevents store-buffering lost wake-ups when two siblings finish simultaneously).

---

## Slide 4: Adapting Binary-Forking to OpenMP & Tuning
**Bullets:**
- **OpenMP Worklist (vs. recursive `omp task`):**
  - Phase-parallel frontier of `(u, begin_edge, end_edge)` chunks
  - High-degree hubs ($|D(u)| > 512$) split into 512-edge chunks for load balance
- **Key Tuning Finding (Adversarial Path, `n=2000`, `1999` rounds):**
  - Unconditional `#pragma omp parallel` per round caused **994.1 ms** at 8 threads (barrier overhead on 1-edge frontiers)
  - Adding an adaptive sequential fast-path (`fsize < 32 && frontier_edges < 2048`) cut this to **0.224 ms** (>4,400× faster) while keeping multi-thread speedups on large frontiers

**Speaker Notes:** Highlight how V3 passes all correctness checks against V1 across 1, 2, 4, and 8 threads, and link to Section 6's TAS-tree vs. V4 atomic-counter discussion using the team's final benchmark plots.
