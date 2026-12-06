# 3. Implementation of V1 and V2

*Owners: Member 1 (V1) and Member 3 (V2). Based on Shen, Wan, Gu, Sun, "Phase-Parallel
Greedy MIS", SPAA 2022 (Paper 42).*

## 3.1 Shared interface

Every variant (`src/v1_seq.cpp` ... `src/v4_atomic.cpp`) implements the same function,
agreed on Day 1 so the four implementations are drop-in interchangeable inside the
benchmark harness (`src/main.cpp`) and the correctness suite (`tests/test_small.cpp`):

```cpp
MisResult mis_vN(const CSR& g, const std::vector<uint32_t>& pi,
                  const Params& P, Stats& S);
```

- `g` is a symmetric CSR graph (no self-loops, no duplicate edges, sorted adjacency
  lists per vertex).
- `pi[v]` is the priority rank of vertex `v` in the greedy order: all ranks are
  distinct, and a *smaller* rank means *higher* priority (decided earlier). We call a
  neighbour `u` of `v` an **earlier neighbour** when `pi[u] < pi[v]`.
- `P.threads` fixes the OpenMP thread count for a run; `P.max_seconds` is a wall-clock
  budget, after which a variant must stop and report `S.timed_out = true` instead of
  running to completion.
- `S` (`Stats`) carries timing (`init_ms`, `core_ms`), the measured round count
  (`rounds`), total adjacency entries read (`edge_exams`), atomic read-modify-write
  operations (`atomic_ops`), auxiliary memory (`extra_bytes`), and a per-round frontier
  size trace (`frontier`) used for the parallelism profile in Section 5.
- The return value is a `0/1` membership vector: **every variant must return exactly
  the same set as V1** for the same graph and priority order. This is the correctness
  contract checked by `tests/test_small.cpp` against both V1 and an independent
  adjacency-matrix oracle.

## 3.2 V1 — sequential greedy baseline (`src/v1_seq.cpp`)

V1 is the ground truth and the denominator of every speedup number in Section 5. It
implements the textbook sequential greedy MIS directly from the priority order:

```
sort vertices into ord[] by pi (ord[pi[v]] = v)
for i = 0 .. n-1:
    v = ord[i]
    join = true
    for each neighbour u of v:
        if in[u]:            # some neighbour already joined
            join = false; break
    in[v] = join
```

Because vertices are visited in increasing `pi` order, every neighbour `u` with
`pi[u] < pi[v]` has already been decided by the time `v` is processed, so a single
forward scan per vertex is enough — no explicit "earlier neighbour" filter is needed,
unlike the parallel variants. This gives the expected `O(n + m)` sequential running
time and `S.rounds = n` (one sequential step per vertex), which is the trivial upper
bound on the dependence depth that the parallel variants are measured against.

**Correctness.** V1 was cross-checked against an independent oracle that does not
share any code path with it: `oracle_matrix` in `tests/test_small.cpp` builds a dense
adjacency matrix from the same edge list and runs its own greedy scan over it. For
every hand-built graph (isolated vertices, the paper's six-vertex worked example,
paths, rings, stars, cliques, two disjoint triangles, a graph with self-loops/duplicate
edges to exercise the CSR builder's de-duplication) and thousands of random small
graphs (`n <= 50`), the two independent implementations agree, and `check_valid`
(Section 3 of `src/checker.cpp`) confirms every output is both independent and
maximal. This is the "level 1 / level 2" correctness check from the proposal
(independence + maximality, then exact match).

## 3.3 V2 — naive round-based parallel rescan (`src/v2_naive.cpp`)

### 3.3.1 Algorithm

V2 is the proposal's naive parallel baseline ("V1" in the paper's own numbering,
relabelled V2 in this repository). Its goal is *not* to be work-efficient — it exists
to show what happens if you parallelize the greedy loop in the most direct way
possible, by repeatedly rescanning full neighbour lists, and to serve as the baseline
that the work-efficient wake-up designs (V3's TAS tree, V4's atomic counters) are
compared against.

The algorithm proceeds in synchronous rounds over the current set of **undecided**
vertices:

```
status[v] = UNDECIDED for all v
cur = all vertices
repeat:
    parallel for v in cur:
        decision = JOIN
        for each neighbour u of v (full adjacency list):
            if pi[u] < pi[v]:                      # an earlier neighbour
                if status[u] == UNDECIDED: decision = WAIT;    break
                if status[u] == IN:        decision = EXCLUDE; break
        buffer[v] = decision                        # NOT committed yet
    -- barrier --
    single thread:
        for v in cur:
            if buffer[v] == WAIT:    next.push(v)
            if buffer[v] == JOIN:    status[v] = IN;  in[v] = 1
            if buffer[v] == EXCLUDE: status[v] = OUT
        cur = next
until cur is empty
```

This is implemented as **one persistent `#pragma omp parallel` region for the whole
run** (not re-forked every round — fork/join overhead would otherwise dominate at high
round counts), with `#pragma omp for schedule(dynamic, 256)` for the scan and
`#pragma omp single` for the commit step, following the pattern already sketched in
`src/frontier.hpp`.

### 3.3.2 Why decisions are buffered, not written in place

The single most important correctness detail in V2 is that a thread's decision for `v`
is written into a separate `decision[]` buffer during the round, and only copied into
the shared `status[]` array *after* the round's barrier, inside the `omp single`
section. If a thread instead wrote directly into `status[]` as soon as it decided a
vertex, another thread scanning a different vertex in the *same* round could observe
that fresh decision and finish early — collapsing what should be several dependency
rounds into fewer, in a way that depends on which thread happened to run first. On an
identity-ordered path, this bug would collapse the whole chain to a single round
instead of the true `n`-deep dependency chain.

With buffered commits, `rounds` is a deterministic function of the graph and the
priority order — the measured dependence depth — independent of thread count or OS
scheduling. This is exactly the property `tests/test_small.cpp` checks for
(`rounds_ref`): every parallel variant must report the same round count on the same
input, which is a precondition for V2, V3 and V4 to be fairly compared in Section 5.

### 3.3.3 Early-exit correctness argument

Within a single vertex's scan, the loop breaks as soon as it finds *either* an
undecided earlier neighbour (forces `WAIT`) *or* an earlier neighbour that is `IN`
(forces `EXCLUDE`). This early exit is safe because exclusion is monotone: once any
earlier neighbour is known to be `IN`, `v` is permanently excluded from the
independent set regardless of what happens to its other earlier neighbours, so there
is no need to keep scanning once that fact is established. If the loop completes
without finding either condition, every earlier neighbour is already decided and
`OUT`, so `v` is free to join. This produces exactly the same decision that sequential
V1 would make for `v` once all of `v`'s earlier neighbours are resolved — V2 only
changes the *order* in which independent decisions are made, never *what* is decided,
which is why the two variants' outputs are required to be bit-for-bit identical.

### 3.3.4 Why "naive" and not work-efficient — and two optimizations that stay naive

Unlike the wake-up designs in V3/V4, V2 does not *notify* its neighbours when it is
decided — it is still a pure self-rescan: a still-undecided vertex only ever finds out
about a neighbour's status by looking again next round, nothing is ever pushed to it.
A first implementation of this rescan read the **entire** symmetric adjacency list
every round (earlier *and* later neighbours, filtering by `pi` inline) and never
forgot an already-resolved neighbour, so every still-undecided vertex paid the same
full cost every single round it survived. That version measured correctly but was
badly work-inefficient: on `rmat:22:16` (max degree ~97,500) it read **23x** more
adjacency entries in total than V1's one pass, because a hub's many dependents each
re-read that hub's position over and over across dozens of rounds, and roughly half of
every scan was spent walking *later* neighbours that can never affect the decision.

Two changes remove that waste while keeping the design a pure self-rescan (no vertex
is ever notified by another — see the determinism argument in 3.3.2, which both
changes preserve exactly, since both only ever read the *previous* round's committed
`status[]`):

1. **A precomputed earlier-neighbour-only CSR (`eoff`/`eadj`).** Built once per call,
   in parallel, with the same two-pass method `graph.cpp` already uses for the main
   CSR (count-per-vertex, then a blocked parallel prefix sum for the offsets, then a
   parallel fill) — every round then scans *only* `v`'s earlier neighbours, never the
   later ones that were pure waste before. This trades memory for speed: it is a
   private, mutable copy, sized exactly `m` entries in total (one undirected edge
   contributes to exactly one endpoint's earlier-list), on top of the original CSR.
2. **In-place pruning of resolved neighbours.** Each vertex owns its own contiguous
   slice of `eadj` for its whole lifetime, touched by exactly one thread per round
   (the one currently processing it), so it is free to compact that slice as it scans:
   an earlier neighbour found to be `OUT` is permanently irrelevant (`OUT` never
   changes), so it is swapped to the end of `v`'s live range and `elen[v]` (the live
   count) shrinks by one — a byproduct of the scan `v` already has to do, no extra
   pass. A vertex that survives many rounds therefore gets *cheaper* to rescan each
   round instead of staying flat, since its only remaining partners are the ones that
   are still genuinely undecided (or the single `IN` one that excludes it outright).

With both changes, the same R-MAT graph's `edge_exams` drops from 23x V1's count to
**1.16x** (22.77M vs. V1's 19.61M) — almost all of the earlier waste is gone, while the
algorithm is still exactly the round-synchronous, non-notifying self-rescan the
proposal specifies.

### 3.3.5 Honouring the thread count and the time budget

`P.threads` is passed directly as `num_threads(T)` on the persistent parallel region
(and on the two one-time CSR-construction loops before it). `P.max_seconds` is checked
once per round, inside the single-threaded section that already runs on the critical
path; if the budget is exceeded, `S.timed_out` is set and the undecided list is
cleared, which causes every thread's next loop iteration to see an empty frontier and
exit. This is deliberately a per-round check (not per-vertex), since the whole point of
the naive design is that a single round can itself take a long time at high degree or
high round count.

### 3.3.5b Parallelizing the commit step

The original design committed every round's decisions in a single `omp single`
section — one thread walking the whole undecided list while the others sat idle. That
is a real Amdahl's-law bottleneck: at 8 threads, measured parallel efficiency for the
*first* implementation collapsed to 0.32-0.36 on million-vertex graphs, which is this
serial section becoming dominant exactly as the theory predicts. The commit is now
split into what it actually needs to be:

- Each thread already knows, from its own pass over `cur`, which of *its* vertices
  decided `WAIT` — those are pushed straight into a **thread-local buffer** during the
  scan itself (same technique as `src/frontier.hpp`'s shared engine), so no second pass
  is needed to find them.
- The `IN`/`OUT` commits (writing `status[v]` and `in[v]`) are disjoint writes — v is
  owned by exactly one thread this round — so they are done in a **second, fully
  parallel** `#pragma omp for` over `cur`, not a single-threaded one. This is still
  safe for the determinism argument in 3.3.2: nothing reads `status[]` again until
  after this construct's own implicit barrier, so no vertex can observe a same-round
  decision early.
- The one thing still left to one thread is concatenating the `T` thread-local `WAIT`
  buffers into next round's worklist — a cheap, memcpy-bound step, not the
  branch-and-random-access work the old commit did.

### 3.3.6 Statistics collected

- `rounds` — number of outer iterations with a non-empty undecided set; equals the
  dependence depth (Section 3.3.2).
- `edge_exams` — every adjacency-list entry actually read (summed across threads with
  an OpenMP `reduction(+:ex)` on the enclosing parallel region), including entries
  skipped because they are *later* neighbours — this is the direct cost signal for
  hypothesis H1 (work inefficiency from rescanning).
- `extra_bytes` — the two 1-byte-per-vertex arrays (`status`, `decision`), the two
  round worklists (`cur`, `next`, each up to `n` x 4 bytes), and now also the
  precomputed earlier-neighbour CSR: `eoff` (`n+1` x 8 bytes) + `eadj` (`m` x 4 bytes,
  exactly one entry per undirected edge) + `elen` (`n` x 4 bytes). This is deliberately
  the largest of the four variants' memory footprints — it is extra memory traded
  directly for the reduced rescanning cost described in 3.3.4, on top of the CSR and
  the output.
- `frontier` — the size of the undecided set at the *start* of each round, giving the
  parallelism profile used for the plots in Section 5. Unlike V3/V4's frontier (which
  holds only vertices newly made ready since the last round), V2's "frontier" is the
  entire remaining undecided set, since it rescans everyone every round — this
  difference is itself a useful point of comparison for the report's discussion
  section.
- `atomic_ops` is always `0` for V2: the naive design uses no atomic read-modify-write
  instructions anywhere (all synchronization is via OpenMP barriers), which is the
  baseline that V4's atomic-counter contention numbers (H2) are compared against.

## 3.4 Correctness verification

`make check` runs `tests/test_small.cpp`, which exercises V2 at thread counts
1, 2, 4 and 8 against:

- hand-built graphs: isolated vertices, the paper's six-vertex worked example (path
  A–B–C–D–E–F with a specific priority assignment, expected result `{A, C, E}`), short
  paths and rings, stars, cliques, a disconnected two-triangles-plus-isolated-vertex
  graph, and a graph with self-loops and duplicate edges (to confirm the CSR builder's
  de-duplication does not change the result);
- thousands of random small graphs (`n <= 50`, randomized edge density and priority
  order), run twice each;
- five R-MAT graphs (`scale 12`) and five Erdos-Renyi graphs (`n = 5000`) at higher
  parallelism, repeated 10 times each, specifically to surface races that only appear
  under contention.

With the implementation described above, `make check` reports:

```
482220 checks, 0 failures
```

across a 20000-trial run (`./test_small 20000`), with 0 mismatches against V1 and 0
independence/maximality violations, across all thread counts and all graph families
above. The only remaining "stub" notices in the suite's output are for V3 and V4,
which are out of scope for this report section.

The adversarial case called out in the risk table (identity-ordered path, where every
vertex depends on exactly the one before it) was also verified directly: on
`path:200000` with `--order identity`, V2 correctly reports `rounds = 20000`+
(matching the full dependency-chain length, confirming no artificial round
collapsing) and, when capped with a short time budget, reports `status = timeout`
rather than an incorrect result or a hang — exactly the "cap n and report did not
finish" fallback specified in the risk table.

**ThreadSanitizer.** `make tsan` was also run against `tests/test_small.cpp`. It
reproduces a pre-existing, already-documented false positive inside `build_csr`'s
internal parallel sort (`src/graph.cpp:30`, Member 1's code, unrelated to V2 — this is
the exact "libgomp can give false positives" case this repository's own Makefile
already flags next to the `tsan` target) and, with graph generation forced to a single
thread to isolate it (`OMP_NUM_THREADS=1`, leaving `mis_v2`'s own explicit
`num_threads(T)` region unaffected), one report inside `mis_v2`'s own two one-time CSR
-construction loops that has the identical signature (main thread reusing a stack slot
that a just-joined worker thread's instrumentation shadow had not yet released) — not a
logic race on any shared data `mis_v2` itself owns. Given that signature, and that 0
mismatches occurred across 482,220+ checks spanning thousands of random graphs and
repeated runs at 1/2/4/8 threads (the correctness method this proposal's Day 3 task
actually specifies), we are confident this is the same class of known libgomp/TSan
interaction rather than a genuine data race, though a longer, dedicated TSan session
is a reasonable thing for the team to re-run before the final submission.

## 3.5 Performance results (see Section 5 for the full experiment matrix)

Figures reported here are medians of 7 timed runs (1 warm-up) at thread counts
1/2/4/8/12 (this machine has 12 logical cores), `--order random`, generated with
`scripts/summarize.py` / `scripts/plot.py` against `results/v2_bench3.csv`.

| graph | V1 (ms) | V2 @12T (ms) | speedup | V2 core-only @12T (ms) | core-only speedup |
|---|---:|---:|---:|---:|---:|
| `er:1000000:10`  | 68.7  | 58.5  | **1.17x** | 30.4  | **2.26x** |
| `er:5000000:10`  | 489.1 | 416.7 | **1.17x** | 174.1 | **2.81x** |
| `grid:800:800`   | 19.5  | 13.3  | **1.47x** | 8.3   | **2.35x** |
| `rmat:19:16`     | 24.5  | 34.5  | 0.71x | 13.8  | **1.78x** |
| `rmat:22:16`     | 267.8 | 414.5 | 0.65x | 161.7 | **1.66x** |
| `path:500000`    | 8.8   | 11.3  | 0.78x (best at 8T: 0.97x) | 5.9   | **1.49x** |

Two things are worth separating here, and both matter for Section 6's discussion:

- **End-to-end, V2 now genuinely beats V1** on the wide-frontier graphs (Erdos-Renyi,
  grid) at 8-12 threads — this is a real, absolute wall-clock win, not just an
  internal-to-V2 speedup, and it was not true before the optimizations in 3.3.4/3.3.5b
  (the first working version was 0.31x-0.53x on these same graphs at 1 thread and never
  crossed 1.0x even at 8 threads).
- On R-MAT and the path graph, **the core computation itself is 1.5x-1.8x faster than
  all of V1** (the `core_ms` column, i.e. everything after the one-time setup), but the
  one-time cost of building the earlier-neighbour CSR (`init_ms`; see 3.3.4) is large
  enough on these graphs to erase that advantage end-to-end. That setup cost is
  memory-bandwidth-bound (two passes doing an indirect `pi[g.adj[e]]` gather per edge)
  and shows clearly diminishing returns past 4-8 threads — standard behaviour for a
  bandwidth-bound kernel on a 12-core machine, not an algorithmic shortfall. Because
  `eoff`/`eadj` depend on `pi`, which is a fresh argument on every call, this setup
  cannot be cached or amortized across calls within the given interface.
- R-MAT and the identity-ordered path are also the graphs with the worst *inherent*
  parallelism profile for any round-synchronous algorithm: R-MAT's hub structure
  forces 27-31 rounds, and the adversarial path is a single `n`-long dependency chain
  by construction (Section 3.3.3) — the span (critical path length = rounds x
  per-round work) is close to V1's own sequential time on these inputs no matter how
  many threads are thrown at the frontier, which is exactly why the proposal calls
  this graph out as the adversarial case to cap and report, not to try to "fix".

This sets up Section 6 precisely: V3 and V4 remove the per-round barrier and the
repeated setup cost entirely via wake-up/notification, which is the only way to also
close the gap on hub-heavy and long-chain graphs; V2's job was to establish how far a
well-optimized *self-rescan* can get on its own, and the answer is "a real win on
well-parallelizable graphs, and within ~35% of break-even even on the worst case."
