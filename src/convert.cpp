// Dataset tool: text edge list -> validated binary cache, with statistics.
//   ./convert data/web-Google.txt data/web-Google.csr      (writes cache, prints stats)
//   ./convert data/web-Google.csr                          (stats only)
//   ./convert in.txt out.csr --no-compact                  (keep original vertex ids)
#include <cstdio>
#include <cstring>
#include <string>
#include "graph.hpp"
#include "stats.hpp"

using namespace std;

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <edge list|.csr> [out.csr] [--no-compact]\n", argv[0]); return 1; }
    string in = argv[1], out;
    bool compact = true;
    for (int i = 2; i < argc; ++i) {
        if (!strcmp(argv[i], "--no-compact")) compact = false;
        else out = argv[i];
    }
    try {
        double t0 = now_ms();
        bool is_bin = in.size() > 4 && in.compare(in.size() - 4, 4, ".csr") == 0;
        CSR g = is_bin ? load_csr(in) : load_edge_list(in, compact);
        double t1 = now_ms();
        string why;
        bool ok = validate_csr(g, &why);
        GraphStats s = graph_stats(g);
        printf("%s: %s in %.0f ms, validate=%s%s\n", in.c_str(), is_bin ? "loaded cache" : "parsed text", t1 - t0,
               ok ? "ok" : "FAILED", ok ? "" : (" (" + why + ")").c_str());
        printf("  n=%u  m=%llu (undirected, after symmetrize + dedupe)  avg_deg=%.2f\n", s.n, (unsigned long long)s.m, s.avg_deg);
        printf("  max_deg=%u  p50=%u  p99=%u  isolated=%u  hubs(deg>=1000)=%u\n", s.max_deg, s.p50, s.p99, s.isolated, s.hubs_1k);
        printf("  CSR memory: %.1f MB\n", (g.off.size() * 8.0 + g.adj.size() * 4.0) / 1e6);
        if (!ok) return 2;
        if (!out.empty()) {
            double t2 = now_ms();
            if (!save_csr(g, out)) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; }
            double t3 = now_ms();
            CSR h = load_csr(out);
            double t4 = now_ms();
            bool same = h.n == g.n && h.off == g.off && h.adj == g.adj;
            printf("  wrote %s (%.0f ms); reload %.0f ms; roundtrip=%s\n", out.c_str(), t3 - t2, t4 - t3, same ? "ok" : "MISMATCH");
            if (!same) return 2;
        }
    } catch (const exception& e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
