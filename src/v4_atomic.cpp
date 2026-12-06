// v4_atomic.cpp -- OWNER: M3 -- STATUS: implemented
// Proposal name: "V4, atomic-counter wake-up" (Type 2 push-based wake-up, Shen/Wan/Gu/Sun SPAA 2022
// Section 5.3), using one shared atomic dependency counter per vertex instead of V3's padded TAS tree.
//
// Each vertex w holds cnt[w], initialised to its number of earlier neighbours (pi[u] < pi[w]). A vertex
// with cnt[w] == 0 at the start has no blockers and joins the MIS immediately -- that initial decision
// pass is round 1 (it touches no edges, matching v2's convention that round 1 resolves every vertex with
// zero earlier neighbours). When a later vertex v is decided, it visits every LATER neighbour w
// (pi[w] > pi[v]):
//   - if v is IN, w is excluded immediately, without touching cnt[w] at all: one compare_exchange of
//     status[w] from UNKNOWN to OUT, and whichever blocker wins that race is the one that pushes w into
//     the next round's frontier. This mirrors V3's "an IN blocker claims its dependents directly" rule --
//     skipping it would make w wait for its SLOWEST earlier neighbour instead of its FIRST already-IN one,
//     which does not change the final MIS membership but inflates `rounds` far past v2's (confirmed
//     experimentally: without this, a hub-heavy R-MAT graph needed 255 rounds here against v2's 26, since
//     every hub dependent had to wait out its entire earlier-neighbour list instead of being excluded by
//     the first settled blocker).
//   - if v is OUT, fetch_sub(cnt[w], 1, ACQ_REL): only when the count hits exactly 0 have ALL of w's
//     earlier neighbours resolved OUT (no earlier neighbour can be IN at that point -- an IN one would
//     have taken the branch above and never decremented), so that thread wins a compare_exchange of
//     status[w] from UNKNOWN to IN and pushes w.
// This is the O(m)-total-work "one shared counter per vertex" alternative to V3's tree: simpler, but every
// one of a hub vertex's many blockers that resolves OUT still contends on that SAME cache line (the exact
// hotspot V3's tree is built to spread out -- hypothesis H2 from the proposal). The propagation loop
// reuses frontier.hpp's shared engine so v3 and v4 differ only in the wake-up rule. `rounds` is still not
// expected to equal v2's exactly on every graph (v2 can resolve a vertex as soon as it STUMBLES ONTO an
// IN blocker while rescanning its own adjacency list in whatever order that list happens to be in, which
// is a scan-order artifact, not a graph invariant -- see tests/test_small.cpp's per-variant rounds check).
#include "mis.hpp"
#include "frontier.hpp"
#include <omp.h>

namespace { enum : uint8_t { UNKNOWN = 0, IN_MIS = 1, OUT_MIS = 2 }; }

MisResult mis_v4(const CSR& g, const std::vector<uint32_t>& pi, const Params& P, Stats& S) {
    S = Stats();
    uint32_t n = g.n;
    if (n == 0) return {};

    int T = P.threads > 0 ? P.threads : 1;
    double t0 = now_ms();

    // ---- Build the later-neighbour-only ("dependents") CSR: out_ptr/out_col. ----
    // Each vertex's dependents are a subset of its OWN adjacency row, so unlike v2's/v3's cross-vertex
    // index this needs no reverse-edge lookup: vertex v fills only its own reserved slice of out_col.
    std::vector<uint32_t> in_deg(n), out_deg(n);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) {
        uint32_t ind = 0, outd = 0;
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            if (pi[g.adj[e]] < pi[(uint32_t)v]) ++ind; else ++outd;
        }
        in_deg[v] = ind;
        out_deg[v] = outd;
    }
    // Blocked parallel exclusive prefix sum of out_deg -> out_ptr (same method as v2_naive.cpp).
    std::vector<uint64_t> out_ptr(n + 1);
    std::vector<uint32_t> bstart(T + 1);
    for (int t = 0; t <= T; ++t) bstart[t] = (uint32_t)((uint64_t)n * t / T);
    std::vector<uint64_t> bsum(T, 0), bbase(T, 0);
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
        uint64_t s = 0;
        for (uint32_t v = bstart[t]; v < bstart[t + 1]; ++v) s += out_deg[v];
        bsum[t] = s;
    }
    for (int t = 1; t < T; ++t) bbase[t] = bbase[t - 1] + bsum[t - 1];
    uint64_t total_dir = T > 0 ? bbase[T - 1] + bsum[T - 1] : 0;
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
        uint64_t run = bbase[t];
        for (uint32_t v = bstart[t]; v < bstart[t + 1]; ++v) { out_ptr[v] = run; run += out_deg[v]; }
    }
    out_ptr[n] = total_dir;
    std::vector<uint32_t> out_col(total_dir);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) {
        uint64_t w = out_ptr[v];
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            uint32_t u = g.adj[e];
            if (pi[u] > pi[(uint32_t)v]) out_col[w++] = u;
        }
    }

    std::vector<uint32_t> cnt(in_deg);     // counts earlier neighbours resolved OUT so far (plain storage)
    std::vector<uint8_t> status(n, UNKNOWN);

    S.init_ms = now_ms() - t0;
    S.extra_bytes = (uint64_t)(n + 1) * 8 + total_dir * 4 + (uint64_t)n * 4 + (uint64_t)n;

    double t1 = now_ms();

    // ---- Round 1: every in-degree-0 vertex has no blockers, so it is always IN. ----
    std::vector<std::vector<uint32_t>> loc(T);
    uint64_t init_frontier_size = 0;
#pragma omp parallel num_threads(T) reduction(+ : init_frontier_size)
    {
        std::vector<uint32_t>& lb = loc[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (long v = 0; v < (long)n; ++v) {
            if (in_deg[v] == 0) {
                status[v] = IN_MIS;
                ++init_frontier_size;
                if (out_deg[v] > 0) lb.push_back((uint32_t)v);
            }
        }
    }
    std::vector<uint32_t> cur;
    cur.reserve(init_frontier_size);
    for (auto& b : loc) { cur.insert(cur.end(), b.begin(), b.end()); b.clear(); }
    S.rounds = 1;
    S.frontier.push_back((uint32_t)init_frontier_size);

    // ---- Wake-up propagation: an IN vertex excludes its dependents directly; an OUT vertex only
    // ---- decrements their counters (see the file header for why these are not symmetric). ----
    auto process = [&](uint32_t v, std::vector<uint32_t>& lb, Counters& c) {
        bool v_in = ld_relaxed(&status[v]) == IN_MIS;
        for (uint64_t e = out_ptr[v]; e < out_ptr[v + 1]; ++e) {
            uint32_t w = out_col[e];
            ++c.ex;
            if (v_in) {
                uint8_t expected = UNKNOWN;
                if (__atomic_compare_exchange_n(&status[w], &expected, OUT_MIS, false,
                                                 __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                    if (out_ptr[w + 1] > out_ptr[w]) lb.push_back(w);
                }
            } else {
                uint32_t old = __atomic_fetch_sub(&cnt[w], 1u, __ATOMIC_ACQ_REL);
                ++c.ao;
                if (old == 1) {
                    uint8_t expected = UNKNOWN;
                    if (__atomic_compare_exchange_n(&status[w], &expected, IN_MIS, false,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                        if (out_ptr[w + 1] > out_ptr[w]) lb.push_back(w);
                    }
                }
            }
        }
    };
    if (!cur.empty()) frontier_loop(T, cur, process, S, P, t1);

    MisResult in(n, 0);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) in[v] = (status[v] == IN_MIS) ? 1 : 0;

    S.core_ms = now_ms() - t1;
    return in;
}
