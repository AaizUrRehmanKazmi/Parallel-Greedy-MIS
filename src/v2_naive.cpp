// v2_naive.cpp -- OWNER: M3 -- STATUS: implemented (optimized)
// Proposal name: "V1, naive parallel baseline" (round-based rescan, Type 1 style frontier finding).
//
// Round-synchronous parallel greedy MIS. Every round, each still-undecided vertex rescans its
// earlier neighbours (pi[u] < pi[v]):
//   - if some earlier neighbour is still undecided -> v waits (stays undecided).
//   - else if some earlier neighbour is IN          -> v is OUT.
//   - else                                          -> v joins the MIS.
// This stays a pure self-rescan (no vertex ever notifies another; that push/wake-up style is
// V3/V4's job): a still-undecided vertex only ever discovers its neighbours' status by looking
// again next round. Two engineering optimizations remove pure waste without changing that:
//
//   1. PRECOMPUTED EARLY-NEIGHBOUR CSR (eoff/eadj). The symmetric input CSR interleaves earlier
//      and later neighbours; scanning it means reading (and then discarding) roughly half of
//      every adjacency list every single round, forever. We build, once, a private mutable copy
//      of just the earlier-neighbour list per vertex (parallel two-pass CSR build, same method
//      as graph.cpp's own loader) and scan only that.
//   2. IN-PLACE PRUNING. An earlier neighbour that resolves to OUT is permanently irrelevant to
//      v (OUT is final) yet a plain rescan re-reads it every round until v itself decides. Each
//      vertex owns its own slice of `eadj` exclusively (only the thread holding v touches it,
//      once per round, strictly after the previous round's barrier), so it can swap a newly-OUT
//      neighbour to the end of its live range and shrink its own `elen[v]`, for free, as a
//      byproduct of the scan it already has to do. This is still a self-rescan -- v discovers
//      the OUT status itself, nothing was pushed to it -- but it means a long-lived vertex's
//      scan cost shrinks round over round instead of staying flat.
//
// Both are safe without extra synchronization because they only ever touch v's own slice, and
// only the committed status from a COMPLETED round is ever read (see below), so neither changes
// what gets decided or when -- only how much re-reading a surviving vertex has to redo.
//
// Decisions are buffered in `decision[]` (or a thread-local WAIT list) during the round and
// committed into `status[]`/`in[]` only AFTER the round's barrier. This is the one part that is
// NOT relaxed: if a thread could observe another vertex's decision from the SAME round, the
// round count would depend on thread scheduling instead of being the deterministic dependence
// depth (tests/test_small.cpp requires the same `rounds` for a given graph regardless of thread
// count or repeat). The commit of already-decided IN/OUT vertices is itself parallelized (a
// second `omp for` over disjoint indices, safe for the same "nothing reads it until after this
// construct's own barrier" reason); only the final concatenation of per-thread WAIT buffers into
// next round's worklist is left on one thread, since it is a cheap memcpy-bound step.
#include "mis.hpp"
#include <omp.h>

namespace {
enum : uint8_t { UNDEC = 0, IN_SET = 1, OUT_SET = 2 };
enum : uint8_t { WAIT = 0, JOIN = 1, EXCLUDE = 2 };
}  // namespace

MisResult mis_v2(const CSR& g, const std::vector<uint32_t>& pi, const Params& P, Stats& S) {
    S = Stats();
    uint32_t n = g.n;
    if (n == 0) return {};

    int T = P.threads > 0 ? P.threads : 1;
    double t0 = now_ms();

    // ---- Build the earlier-neighbour-only CSR (eoff/eadj), parallel two-pass construction. ----
    std::vector<uint32_t> edeg(n);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) {
        uint32_t c = 0;
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e)
            if (pi[g.adj[e]] < pi[(uint32_t)v]) ++c;
        edeg[v] = c;
    }
    // Blocked parallel exclusive prefix sum of edeg -> eoff (a plain serial scan over n would be
    // the only non-parallel part of init on a multi-million-vertex graph; this keeps it O(n/T)).
    std::vector<uint64_t> eoff(n + 1);
    std::vector<uint32_t> bstart(T + 1);
    for (int t = 0; t <= T; ++t) bstart[t] = (uint32_t)((uint64_t)n * t / T);
    std::vector<uint64_t> bsum(T, 0), bbase(T, 0);
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
        uint64_t s = 0;
        for (uint32_t v = bstart[t]; v < bstart[t + 1]; ++v) s += edeg[v];
        bsum[t] = s;
    }
    for (int t = 1; t < T; ++t) bbase[t] = bbase[t - 1] + bsum[t - 1];
    uint64_t total_early = T > 0 ? bbase[T - 1] + bsum[T - 1] : 0;
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
        uint64_t run = bbase[t];
        for (uint32_t v = bstart[t]; v < bstart[t + 1]; ++v) { eoff[v] = run; run += edeg[v]; }
    }
    eoff[n] = total_early;
    std::vector<uint32_t> eadj(eoff[n]);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) {
        uint64_t w = eoff[v];
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            uint32_t u = g.adj[e];
            if (pi[u] < pi[(uint32_t)v]) eadj[w++] = u;
        }
    }
    std::vector<uint32_t> elen(edeg);  // live-count per vertex; shrinks as OUT entries are pruned

    MisResult in(n, 0);
    std::vector<uint8_t> status(n, UNDEC);
    std::vector<uint8_t> decision(n, WAIT);
    std::vector<uint32_t> cur(n), next;
    for (uint32_t v = 0; v < n; ++v) cur[v] = v;
    next.reserve(n);
    std::vector<std::vector<uint32_t>> loc(T);

    S.init_ms = now_ms() - t0;
    S.extra_bytes = (uint64_t)n * 2                        // status + decision
                    + (uint64_t)n * 4 * 2                   // cur + next worklists
                    + (uint64_t)(n + 1) * 8 + eoff[n] * 4    // eoff + eadj (early-neighbour CSR)
                    + (uint64_t)n * 4;                       // elen

    uint64_t ex = 0;
    bool timed_out = false;
    size_t sz = cur.size();

    double t1 = now_ms();
#pragma omp parallel num_threads(T) reduction(+ : ex)
    {
        std::vector<uint32_t>& lb = loc[omp_get_thread_num()];
        while (true) {
#pragma omp single
            { sz = cur.size(); }
            if (sz == 0) break;

#pragma omp for schedule(dynamic, 256)
            for (long i = 0; i < (long)sz; ++i) {
                uint32_t v = cur[i];
                uint64_t base = eoff[v];
                uint32_t len = elen[v];
                uint8_t d = JOIN;
                uint32_t k = 0;
                while (k < len) {
                    uint32_t u = eadj[base + k];
                    ++ex;
                    uint8_t su = status[u];
                    if (su == UNDEC) { d = WAIT; break; }
                    if (su == IN_SET) { d = EXCLUDE; break; }
                    // su == OUT_SET: permanently irrelevant to v -- prune in place.
                    --len;
                    eadj[base + k] = eadj[base + len];  // re-check the swapped-in entry next loop
                }
                elen[v] = len;
                if (d == WAIT) lb.push_back(v);
                else decision[v] = d;
            }

            // Parallel commit of this round's IN/OUT decisions: disjoint indices, and nothing
            // reads status[]/in[] again until after this construct's own implicit barrier.
#pragma omp for schedule(dynamic, 256)
            for (long i = 0; i < (long)sz; ++i) {
                uint32_t v = cur[i];
                uint8_t d = decision[v];
                if (d == JOIN) { status[v] = IN_SET; in[v] = 1; decision[v] = WAIT; }
                else if (d == EXCLUDE) { status[v] = OUT_SET; decision[v] = WAIT; }
            }

#pragma omp single
            {
                next.clear();
                for (auto& b : loc) { next.insert(next.end(), b.begin(), b.end()); b.clear(); }
                S.frontier.push_back((uint32_t)sz);
                S.rounds++;
                cur.swap(next);
                if (now_ms() - t1 > P.max_seconds * 1000.0) { timed_out = true; cur.clear(); }
            }
        }
    }
    S.edge_exams = ex;
    S.timed_out = timed_out;
    S.core_ms = now_ms() - t1;
    return in;
}
