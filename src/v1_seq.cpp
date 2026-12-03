// v1_seq.cpp = sequential greedy MIS; it is the proposal's "V0". Ground truth for correctness
// and the denominator of every speedup. O(n + m): scan vertices in priority order, join if no neighbour joined yet.
#include "mis.hpp"

MisResult mis_v1(const CSR& g, const std::vector<uint32_t>& pi, const Params&, Stats& S) {
    S = Stats();
    uint32_t n = g.n;
    double t0 = now_ms();
    std::vector<uint32_t> ord(n);
    for (uint32_t v = 0; v < n; ++v) ord[pi[v]] = v;
    MisResult in(n, 0);
    S.init_ms = now_ms() - t0;
    S.extra_bytes = (uint64_t)n * 4;

    double t1 = now_ms();
    uint64_t ex = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t v = ord[i];
        bool ok = true;
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            ++ex;
            if (in[g.adj[e]]) { ok = false; break; }
        }
        if (ok) in[v] = 1;
    }
    S.core_ms = now_ms() - t1;
    S.edge_exams = ex;
    S.rounds = n;  // sequential steps
    return in;
}
