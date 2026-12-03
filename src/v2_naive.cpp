// v2_naive.cpp  -- OWNER: M3  -- STATUS: placeholder (TODO)
// Proposal name: "V1, naive parallel baseline" (round-based rescan, Type 1 style frontier finding).
//
// WHAT TO IMPLEMENT
//   Round-synchronous parallel greedy MIS that RESCANS neighbour lists every round (not work-efficient):
//     repeat until no undecided vertex is left:
//       parallel for over the undecided vertices v:
//         scan v's neighbours u with pi[u] < pi[v] (earlier neighbours);
//         if some earlier neighbour is still undecided  -> v waits (stays in the undecided list);
//         else v joins the MIS iff no earlier neighbour is IN, otherwise v is OUT.
//       commit this round's decisions only AFTER the barrier.
//
// WHY "COMMIT AFTER THE BARRIER" MATTERS
//   If threads see each other's decisions inside the same round, the number of rounds depends on thread timing
//   and no longer equals the dependence depth (on a path with identity order it even collapses to 1 round).
//   With committed decisions, rounds is deterministic and equals the dependence depth, so v2, v3, v4 must all
//   report the SAME rounds on the same input (tests/test_small.cpp asserts this).
//
// CHECKLIST (definition of done)
//   [ ] `make check` prints 0 failures and no "stub" note for v2   (output equals v1 for 1..8 threads)
//   [ ] fill Stats: init_ms, core_ms, rounds, edge_exams (count every adjacency entry read), extra_bytes,
//       frontier (undecided count per round, used for the parallelism profile)
//   [ ] honour P.threads (num_threads(T)) and P.max_seconds (set S.timed_out = true and stop; the adversarial
//       path with identity order makes this version O(n * rounds))
//   [ ] one persistent `omp parallel` region with `omp for schedule(dynamic, 256)` + `omp single` for the commit
//       (see src/frontier.hpp for the same pattern); do not fork a new region per round
//   [ ] return {} for n == 0
// A working version exists in reference/v2_naive.cpp (`make ref`): use it to check your numbers, then write your own.
#include "mis.hpp"

MisResult mis_v2(const CSR& g, const std::vector<uint32_t>& pi, const Params& P, Stats& S) {
    // TODO(M3): replace this body. Placeholder so the project builds and the harness runs.
    MisResult out = mis_v1(g, pi, P, S);
    S.is_stub = true;
    S.rounds = 0;
    return out;
}
