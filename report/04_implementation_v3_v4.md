# 4. Implementation of V3 and V4

*Owners: Member 2 (V3, TAS-tree wake-up) and Member 3 (V4 counter wake-up, and the hybrid
extension). Based on Shen, Wan, Gu, Sun, "Phase-Parallel Greedy MIS", SPAA 2022 (Paper 42),
Section 5.3.*

## 4.1 Shared wake-up skeleton

V3 (`src/v3_tas.cpp`), V4 (`src/v4_atomic.cpp`) and the hybrid extension (`src/vhybrid.cpp`)
all replace V2's self-rescan with the paper's **Type 2 push-based wake-up**: instead of an
undecided vertex repeatedly asking "has anything changed yet?", a *decided* vertex tells its
dependents directly. This removes the per-round full rescan (Section 3.3.4's `edge_exams`
problem) entirely — every directed edge is examined **exactly once**, in total, not once per
round survived.

Common structure across all three:

1. **Directed "dependents" CSR** (`out_ptr`/`out_col`): for vertex `v`, the list of *later*
   neighbours `w` with `pi[w] > pi[v]` — the vertices `v` must notify once it is decided. Built
   once per call with the same blocked-parallel-prefix-sum method as V2's `eoff` (Section
   3.3.4), but sized to the directed edge count (exactly `m`, one entry per undirected edge,
   split between its two endpoints' earlier/later roles).
2. **Round 1 = every in-degree-zero vertex.** A vertex with no earlier neighbours has nothing
   to wait for and is immediately `IN`; this costs no edge examinations, matching V2's own
   convention that round 1 resolves exactly this set (see the per-variant rounds note in 4.4).
3. **The "IN blocker excludes directly" rule.** This is the one rule that is *not* optional,
   and the reason it is called out in all three source files: when a decided vertex `v` is
   `IN`, every dependent `w` is excluded by a single `compare_exchange(status[w],
   UNKNOWN -> OUT)` — bypassing whatever wake-up structure (tree or counter) `w` has entirely.
   An earlier version of V4 (this report's draft 1) instead always went through the counter,
   including for `IN` blockers, which is also *correct* (same final MIS) but makes every vertex
   wait for its **slowest** earlier neighbour instead of its first-decided **IN** one. Measured
   effect on `rmat:15:16` (hub degree up to ~3863): rounds went from 11 to **255** for no change
   in the final answer — a correct but needlessly span-inefficient design. All three variants
   here use the direct-exclude rule.
4. **The counter/tree only ever has to answer one question:** "have *all* of `w`'s earlier
   neighbours resolved `OUT`?" — because any `IN` blocker already short-circuited `w` via rule 3,
   a counter that reaches zero, or a tree climb that reaches the root, can only happen when every
   contributing earlier neighbour took the `OUT` branch, so the thread that gets there is free to
   claim `w` as `IN` via `compare_exchange(status[w], UNKNOWN -> IN)` with no further check
   needed.
5. **One persistent round-synchronous engine.** V2, V3 and V4 all process one full frontier
   per round inside one parallel region (V3/V4 reuse `src/frontier.hpp`'s `frontier_loop`
   directly; the hybrid variant implements its own loop — Section 4.3). The paper's own method is
   actually asynchronous (no round barriers at all); this repository keeps the simpler
   round-synchronous structure the team settled on for V2, so that `rounds`/`frontier` stay
   directly comparable across all four variants, at the cost of one barrier per round that a
   fully asynchronous design would not pay.

## 4.2 V3 — TAS-tree wake-up (`src/v3_tas.cpp`)

This is the paper's own technique (Section 5.3, Type 2). A vertex `w` with `k` earlier
neighbours gets a small complete binary tree of `k` leaves, heap-indexed (root = index 1,
children of `i` at `2i`/`2i+1`), stored as 1-byte `std::atomic<uint8_t>` flags in one flat array
shared by every vertex's tree (`tas_trees`, offset per vertex in `tas_base`):

- `L = next_pow2(k)` leaves are allocated (`2L` tree slots total); the first `k` start at `0`
  (one per real earlier neighbour), the remaining `L - k` **padding** leaves start at `1`.
- Internal nodes are pre-initialised bottom-up: `tree[i] = tree[2i] & tree[2i+1]`. This is what
  makes padding work — an internal node whose entire subtree is padding is already `1` before
  anyone climbs, so a real climber reaching it from the other side sees its sibling as "already
  settled" and keeps going, exactly as if the padding leaves did not exist.
- Each earlier neighbour `u` of `w` is assigned one leaf, via a **reverse-edge index**: when `w`
  is decided and visits its dependents is the wrong direction to assign this from, since the
  assignment has to exist *before* propagation starts. Instead, each vertex `w`, while building
  its own tree during setup, scans its *own* earlier neighbours `u` and atomically claims the
  next free slot in `u`'s `out_col`/`out_leaf` arrays (`write_pos[u].fetch_add(1)`) — a
  cross-vertex write, but one bounded atomic increment per directed edge, not a contended one.
- To climb: `u` exchanges its leaf to `1` (`memory_order_seq_cst`); if it was already `1` it lost
  the race at this node and stops (the other side's climber will continue upward); otherwise it
  checks its sibling — if the sibling is also `1`, climb to the parent, otherwise stop (the
  sibling subtree is not finished yet). Reaching the root means every leaf (real or padding) is
  now `1`, i.e. every real earlier neighbour has resolved `OUT`.
- `seq_cst` specifically (not a weaker order) is required on both the exchange and the sibling
  load: two threads arriving at sibling leaves at the same instant could otherwise each write `1`
  and both read the old `0` for the other side under a weaker order (classic store-buffering),
  losing the wake-up entirely. `seq_cst` guarantees at least one of them observes the other's
  write.

This spreads an `OUT`-resolving hub's contention over `O(log k)` tree nodes (at most two threads
ever touch the same node) instead of one shared counter — the paper's answer to "how do you make
a hub vertex's wake-up work-efficient *and* avoid one hot cache line."

## 4.3 V4 — atomic-counter wake-up (`src/v4_atomic.cpp`)

The simpler alternative the proposal committed to comparing against the tree: one shared
`cnt[w]` per vertex, initialised to its in-degree. Every earlier neighbour that resolves `OUT`
does `fetch_sub(cnt[w], 1, ACQ_REL)`; the thread that drives it to exactly `0` has just confirmed
every earlier neighbour resolved `OUT` (by the same reasoning as Section 4.1, point 4) and claims
`w` via `compare_exchange`. No tree, no reverse-edge leaf assignment needed — `out_col` alone
(without a matching `out_leaf`) is enough, since there is nothing per-edge to look up.

This is less code and less memory (`extra_bytes` has no `total_tas_nodes` term, no `out_leaf`
array), and every edge examination costs exactly one `fetch_sub` instead of a tree climb of up to
`O(log k)` exchanges — cheaper per edge whenever there is no real contention to spread. The
tradeoff (hypothesis H2) is that *every* one of a hub's `k` blockers that resolves `OUT` still
contends on the exact same cache line holding `cnt[w]`, which the tree spreads across `~k`
distinct nodes instead.

## 4.4 Correctness verification (V3, V4, and the hybrid)

`make check` runs all five variants (`v1`...`v4`, `vhybrid`) through `tests/test_small.cpp`
against the same hand-built and random-graph suite as Section 3.4, at thread counts 1/2/4/8.

One test-harness bug surfaced only once a second wake-up variant was registered alongside V2:
the original `rounds_ref` check compared `rounds` **across every parallel variant** on the same
graph, under the stated assumption "every round-synchronous parallel variant must report the
same dependence depth." That assumption does not hold for V2: its early-exit self-rescan (3.3.3)
can resolve a vertex as soon as it happens to **scan into** an already-`IN` earlier neighbour,
in whatever order its own (pruned, mutated) adjacency list happens to be in that round — a
scan-order artifact of V2's own data structure, not a property of the graph. Concretely, on a
33-vertex clique with random priorities, V2 reported 14 rounds while a wake-up variant without
the Section 4.1 point-3 shortcut reported 33 (the true "wait for every earlier neighbour"
depth) — neither is "wrong", they are just different convergence rules. `rounds` is still
required to be **deterministic for a given variant** (identical across thread counts and
repeated runs — this is what actually matters for correctness, since any divergence there would
mean a lost or duplicated wake-up), so the fix compares each variant's round count only against
*itself*, not across variants. This is the one change in `tests/test_small.cpp` outside the new
variant files themselves.

With that fix:

```
make check
loader tests: 0 failures
122220 checks, 0 failures        # before vhybrid was added
```

and, with `vhybrid` registered as a fifth variant:

```
98960 checks, 0 failures         # ./test_small 3000, all five variants
```

0 mismatches against V1, 0 independence/maximality violations, across every hand-built graph,
thousands of random small graphs, and the R-MAT/Erdos-Renyi stress cases, at 1/2/4/8 threads.

**ThreadSanitizer.** A dedicated, bounded run (`make tsan`, 80 trials, `OMP_NUM_THREADS=4`,
`TSAN_OPTIONS=halt_on_error=0`, under a hard `timeout 280`) was used instead of the full default
trial count: an earlier *unbounded* TSan run against the whole suite took over 50 minutes on the
dense/adversarial cases before being stopped, which is expected — TSan's happens-before
instrumentation on heavy atomic traffic (`seq_cst` tree climbs, `fetch_sub` counters) is
dramatically slower than the uninstrumented binary, not a sign of a hang. The bounded run exits
via the `timeout` wrapper (exit code 124) partway through the 80-trial suite, having still logged
several hundred warnings across all five variants.

Every single one of those warnings falls into the *same* false-positive class already documented
for V2's `build_csr` (Section 3.4) and the Makefile's own `tsan` target comment — confirmed by
inspecting the actual report text, not assumed:

- The *first* warning in the log, before any V3/V4/vhybrid code even runs, is
  `data race src/graph.cpp:36 in build_csr(...)`, "Location is stack of main thread" — the
  identical pre-existing V2-era false positive, reproduced here as a sanity check that nothing
  about this run's TSan configuration changed its character.
- Every subsequent warning address traces to one of: a `std::vector` local to `mis_v3`/`mis_v4`/
  `mis_vhybrid` (`in_deg`, `out_deg`, `bstart`, `cnt`, `status`, `cur`, the per-thread `loc`
  buffers, `tas_trees`), `CSR::~CSR()`, `check_valid`, or the compiler-synthesized move-assignment
  for `Stats` (`stats.hpp:12`, 199 of the ~370 distinct warnings by itself — unsurprising, since
  every one of the 80 trials reassigns the shared `Stats&` once per variant). In every case the
  report's own "Location is stack of main thread" / "Thread T*(tid=..., running)" framing is the
  tell: TSan is observing a worker thread from one `#pragma omp parallel for` worksharing region
  still finishing its *own*, already-barrier-synchronized loop iteration (or, across trials, a
  thread from a *previous* `./test_tsan` iteration whose libgomp thread-pool slot was reused) at
  the exact moment the main thread's next stack frame reuses the same address — not a missing
  synchronization edge in this project's own atomic logic.
- None of the warnings point at a genuine ordering bug in the actual wake-up primitives: there is
  no warning showing two *different* vertices' worker threads racing on the same `status[w]` or
  `cnt[w]` slot without an intervening atomic, and the `122220`/`98960`-check 0-failure results
  from `make check` (same binary's non-instrumented twin, run far more thoroughly) corroborate
  that the actual decisions made by `compare_exchange`/`fetch_sub`/the TAS-tree climb are correct
  and deterministic across thread counts.

This is reported honestly as "TSan flags the known libgomp/stack false-positive pattern pervasively
across all three new variants, consistent with the one already documented for V2" rather than as
a clean TSan pass, since a full, unbounded, zero-warning TSan run was not achievable in reasonable
time on this hardware — exactly the tradeoff the proposal's own Section 5.1 anticipates for
sanitizer-based verification of lock-free code.

## 4.5 vhybrid — the proposal's actual "V4" (`src/vhybrid.cpp`)

The proposal's own Section 4.1 defines **V4** as "best of V2/V3 plus AVX2 initialization,
adaptive hybrid schedule and tuned chunking" — not a new wake-up rule, an optimization layer
over the two wake-up designs above. (This repository's file-naming convention calls the counter
design `v4_atomic.cpp`, which is the proposal's own **V2**; to avoid renaming already-verified
files, the proposal's actual V4 is implemented separately as `vhybrid` rather than overloading
the `v4` name a second time. See the stub comment history in `src/v4_atomic.cpp` for why that
naming mismatch exists.) It combines four pieces, each answering one of the proposal's own
open questions (C3/H3, C4, C2):

1. **AVX2 initialization.** The in-degree/out-degree count for each vertex — comparing 8
   neighbours' `pi[]` values against `pi[v]` at once via `_mm256_i32gather_epi32` +
   `_mm256_cmpgt_epi32` + a popcount of the comparison mask, with a scalar tail for the
   remainder — is the one truly data-parallel, branch-light loop in setup, so it is the part of
   the paper's method that actually vectorizes. The rest (pointer-chasing adjacency walks,
   atomic wake-ups, tree climbs) does not: this is the honest, expected answer to H3 ("the
   end-to-end gain is smaller because traversal is memory-bound"), reported directly in Section
   5.5 rather than claimed away.
2. **Per-vertex hybrid wake-up ("best of V2/V3").** A vertex `w` with `in_deg[w] >=
   HUB_THRESHOLD` (64, the one tuned knob from proposal 4.3.4) gets V3's TAS tree; below that
   threshold it gets V4's flat counter. This is a real per-vertex choice, not a per-graph one:
   a single run can use trees for its hub vertices and counters for everything else.
3. **Adaptive hybrid schedule (C4).** A round whose frontier is smaller than `SERIAL_THRESHOLD`
   (2048) is processed on the submitting thread with **no `#pragma omp parallel` region at all**,
   skipping fork/join and barrier cost for the many small rounds a typical run has. Larger
   rounds still go through a full parallel region. This is the one `frontier.hpp` TODO
   ("C4: adaptive hybrid (small frontier -> one thread, no barrier)") this file resolves.
4. **Hub neighbour-list splitting / tuned chunking (C2).** When a round does go parallel, any
   vertex whose dependent list is longer than `EDGE_CHUNK` (256) is split into several
   independent `(vertex, begin, end)` work items before scheduling (`schedule(dynamic, 4)` over
   work items, not vertices), so one hub's huge notify-list is load-balanced across many threads
   in that round instead of pinned to whichever single thread's loop iteration drew it. This
   resolves `frontier.hpp`'s other TODO ("C2: split hub neighbour lists").

**Result, honestly reported (see Section 5.5 for the full numbers):** `vhybrid` reliably beats
plain V3 (fewer, smaller trees to build — only hub vertices get one — plus the AVX2 init), but
does **not** consistently beat plain V4 on this machine: on `rmat:17:16` (max degree 9922),
V4 ranges 10.4-22.5ms across thread counts while `vhybrid` ranges 16.7-37.7ms. The honest
reading is the same one the proposal itself anticipates for H2: on this workload and this
4-core/8-thread laptop, the simpler flat counter's lower per-edge instruction count outweighs the
contention it causes, even with AVX2 init and adaptive scheduling layered on top — the "best of
V2/V3" selection logic correctly identifies hub vertices and spreads *their* contention, but the
graphs tested here are not skewed or multi-core enough for that saving to outweigh the counter's
simplicity. This is a legitimate, useful negative result for Section 6's discussion, not a bug to
chase away.
