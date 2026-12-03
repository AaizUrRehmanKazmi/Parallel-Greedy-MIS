// v4_atomic.cpp  -- OWNER: M3  -- STATUS: placeholder (TODO)
// Proposal name: "V2, counter wake-up" (work-efficient, hub contention).
//
// WHAT TO IMPLEMENT
//   Same wake-up idea as v3 but with one atomic counter per vertex instead of a TAS tree:
//     cnt[v] = number of earlier neighbours (parallel init); vertices with cnt == 0 form the first frontier.
//     When v is decided it visits each later neighbour w:  old = fetch_sub(cnt[w], 1);  if (old == 1) wake w.
//     v joins the MIS iff has_in[v] == 0 when it is processed; a decided IN vertex sets has_in[w] = 1 for its later
//     neighbours BEFORE the decrement.
//   O(m) work, but all threads decrementing the counter of a hub vertex hit one cache line (the contention the TAS tree
//   is meant to spread out; this is hypothesis H2).
//
// NOTES
//   - Memory ordering: has_in[w] store, then __atomic_fetch_sub(..., __ATOMIC_ACQ_REL); the thread that sees old == 1
//     is the waker and must see all predecessors' has_in stores.
//   - Use frontier_loop from src/frontier.hpp (shared frontier engine) so v3 and v4 differ only in the wake-up rule.
//   - rounds must equal v2's and v3's on the same input.
//   - Optional later: split hub neighbour lists into sub-chunks, schedule/chunk sweeps, adaptive hybrid threshold (C2, C4).
//
// CHECKLIST (definition of done)
//   [ ] `make check` prints 0 failures and no "stub" note for v4
//   [ ] Stats: init_ms, core_ms, rounds, edge_exams, atomic_ops (= decrements), extra_bytes, frontier
//   [ ] return {} for n == 0; honour P.threads and P.max_seconds
// A working version exists in reference/v4_atomic.cpp (`make ref`): use it to check your numbers, then write your own.
#include "mis.hpp"

MisResult mis_v4(const CSR& g, const std::vector<uint32_t>& pi, const Params& P, Stats& S) {
    // TODO(M3): replace this body. Placeholder so the project builds and the harness runs.
    MisResult out = mis_v1(g, pi, P, S);
    S.is_stub = true;
    S.rounds = 0;
    return out;
}
