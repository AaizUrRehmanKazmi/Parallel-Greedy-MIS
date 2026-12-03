// v3_tas.cpp  -- OWNER: M2  -- STATUS: placeholder (TODO)
// Proposal name: "V3, the paper's TAS-tree wake-up" (Shen, Wan, Gu, Sun, SPAA 2022, Section 5.3, Algorithm 4, Fig. 4).
//
// WHAT TO IMPLEMENT
//   Greedy MIS where a vertex w is woken exactly when its LAST earlier neighbour has been decided, using one
//   small complete binary tree of test-and-set (TAS) flags per vertex instead of rescanning or a counter.
//   For a vertex w with k earlier neighbours (pi[u] < pi[w]):
//     k == 0 : ready at the start (initial frontier).
//     k == 1 : one arrival wakes w, no flags needed.
//     k >= 2 : L = next power of two >= k leaves, heap-indexed (root = 1, parent(p) = p >> 1), one 1-byte flag per
//              internal node (1 .. L-1); leaf i of w's tree belongs to w's i-th earlier neighbour.
//   When a vertex v is decided it visits every LATER neighbour w and climbs w's tree from v's leaf:
//        p = L[w] + slot(v in w);   while (p > 1) { old = TAS(flag[p >> 1]);  if (old == 0) stop;  p >>= 1; }
//        reached the root -> wake w (push it into the next frontier).   First arrival stops, second continues.
//   Total work O(m): a tree with k leaves has k-1 internal nodes and each is touched at most twice.
//
// THE TRICKY PARTS (read these before coding)
//   1. Padding: when k is not a power of two, the extra leaves k..L-1 must count as "already arrived". Pre-mark them
//      at initialisation by climbing from each padding leaf with the same rule (sequential per vertex is fine).
//   2. Reverse-edge index: for each directed edge v->w (v earlier) you need v's leaf slot inside w's tree. Precompute
//      it once (array indexed like g.adj). Neighbour lists are sorted, so std::lower_bound finds the reverse edge;
//      it is cache-miss bound and a good optimisation target (hypothesis H2).
//   3. Each decided vertex notifies each later neighbour exactly ONCE (a lost or duplicated notification gives a
//      wrong MIS or a hang). In an asynchronous variant that excludes vertices early, guard the notification
//      with an atomic compare-and-swap on the vertex status, or the second notification will hit an already
//      set parent flag and wake a vertex too early.
//   4. Memory ordering: write has_in[w] BEFORE the test-and-set (use __atomic_exchange_n with __ATOMIC_ACQ_REL),
//      so the thread that wakes w sees every predecessor's decision.
//   5. Round-synchronous version first (use frontier_loop in src/frontier.hpp); it must report the same `rounds`
//      as v2 and v4. An asynchronous, barrier-free version is an optional extension.
//
// CHECKLIST (definition of done)
//   [ ] `make check` prints 0 failures and no "stub" note for v3 (equals v1 for 1..8 threads, 20+ repeats)
//   [ ] Stats: init_ms, core_ms, rounds, edge_exams, atomic_ops (= TAS steps), extra_bytes (flags + slot index), frontier
//   [ ] return {} for n == 0; honour P.threads and P.max_seconds
//   [ ] run on the SNAP graphs: no hang, no mismatch (use ./mis --graph bin:data/web-Google.csr ...)
// A working version exists in reference/v3_tas.cpp (`make ref`): use it to check your numbers, then write your own.
#include "mis.hpp"

MisResult mis_v3(const CSR& g, const std::vector<uint32_t>& pi, const Params& P, Stats& S) {
    // TODO(M2): replace this body. Placeholder so the project builds and the harness runs.
    MisResult out = mis_v1(g, pi, P, S);
    S.is_stub = true;
    S.rounds = 0;
    return out;
}
