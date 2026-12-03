// Benchmark harness: loads/generates one graph, runs the chosen variants, checks every result,
// appends one CSV row per run and prints a median summary.
//   ./mis --graph rmat:20:16 --order random --version all --threads 1,2,4,8 --runs 10 --csv results/rmat20.csv
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <sys/stat.h>

#include "checker.hpp"
#include "mis.hpp"

using namespace std;

static vector<int> parse_list(const string& s) {
    vector<int> r;
    stringstream ss(s);
    string t;
    while (getline(ss, t, ',')) r.push_back(stoi(t));
    return r;
}

static double median(vector<double> v) {
    if (v.empty()) return -1;
    sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    map<string, string> a = {{"graph", "er:100000:10"}, {"order", "random"}, {"version", "all"},
                             {"threads", "1"}, {"runs", "5"}, {"warmup", "1"}, {"seed", "1"},
                             {"timeout", "120"}, {"csv", ""}, {"profile", ""}, {"check", "1"}};
    for (int i = 1; i + 1 < argc; i += 2) {
        if (strncmp(argv[i], "--", 2) != 0) { fprintf(stderr, "bad arg %s\n", argv[i]); return 1; }
        a[argv[i] + 2] = argv[i + 1];
    }
    uint64_t seed = stoull(a["seed"]);
    int runs = stoi(a["runs"]), warmup = stoi(a["warmup"]);
    bool check = a["check"] != "0";
    double timeout = stod(a["timeout"]);

    double tl = now_ms();
    CSR g = make_graph(a["graph"], seed);
    vector<uint32_t> pi = make_priorities(g, a["order"], seed);
    uint32_t maxdeg = 0;
    for (uint32_t v = 0; v < g.n; ++v) maxdeg = max(maxdeg, g.deg(v));
    printf("graph=%s order=%s n=%u m=%llu maxdeg=%u (load %.0f ms)\n", a["graph"].c_str(), a["order"].c_str(),
           g.n, (unsigned long long)g.m(), maxdeg, now_ms() - tl);

    // ground truth (not timed)
    Params p0; Stats s0;
    MisResult ref = mis_v1(g, pi, p0, s0);

    ofstream csv;
    if (!a["csv"].empty()) {
        struct stat st;
        bool fresh = stat(a["csv"].c_str(), &st) != 0;
        csv.open(a["csv"], ios::app);
        if (fresh)
            csv << "version,graph,order,n,m,max_deg,threads,run,time_ms,init_ms,core_ms,rounds,edge_exams,"
                   "atomic_ops,extra_bytes,mis_size,status\n";
    }

    vector<int> tlist = parse_list(a["threads"]);
    printf("%-6s %-8s %12s %10s %10s %10s %14s %s\n", "ver", "threads", "median_ms", "init_ms", "rounds",
           "speedup", "edge_exams", "status");
    double v1_median = -1;
    for (const Variant& var : variants()) {
        if (a["version"] != "all" && a["version"] != var.name) continue;
        for (int T : tlist) {
            if (!var.parallel && T != tlist[0]) continue;
            int Tuse = var.parallel ? T : 1;
            Params P; P.threads = Tuse; P.max_seconds = timeout;
            string status = "ok";
            vector<double> times;
            Stats last;
            for (int r = -warmup; r < runs; ++r) {
                Stats S;
                double t0 = now_ms();
                MisResult out = var.fn(g, pi, P, S);
                double ms = now_ms() - t0;
                string st = "ok";
                if (S.is_stub) st = "stub";
                else if (S.timed_out) st = "timeout";
                else if (check) {
                    string why;
                    if (!check_valid(g, out, &why)) st = "invalid(" + why + ")";
                    else if (!check_equal(out, ref, &why)) st = "mismatch(" + why + ")";
                }
                if (st != "ok") status = st;
                if (r < 0) continue;  // warm-up
                uint64_t sz = 0;
                for (uint8_t x : out) sz += x;
                if (st == "ok") times.push_back(ms);
                if (csv.is_open())
                    csv << var.name << ',' << a["graph"] << ',' << a["order"] << ',' << g.n << ',' << g.m() << ','
                        << maxdeg << ',' << Tuse << ',' << r << ',' << ms << ',' << S.init_ms << ',' << S.core_ms
                        << ',' << S.rounds << ',' << S.edge_exams << ',' << S.atomic_ops << ',' << S.extra_bytes
                        << ',' << sz << ',' << st << '\n';
                last = S;
                if (S.timed_out) break;
            }
            double med = median(times);
            if (strcmp(var.name, "v1") == 0) v1_median = med;
            if (!a["profile"].empty() && last.frontier.size() > 0) {
                string fn = a["profile"] + "_" + var.name + "_t" + to_string(Tuse) + ".txt";
                ofstream pf(fn);
                for (uint32_t f : last.frontier) pf << f << '\n';
            }
            printf("%-6s %-8d %12.2f %10.2f %10llu %10.2f %14llu %s\n", var.name, Tuse, med, last.init_ms,
                   (unsigned long long)last.rounds, (med > 0 && v1_median > 0) ? v1_median / med : 0.0,
                   (unsigned long long)last.edge_exams, status.c_str());
            fflush(stdout);
        }
    }
    return 0;
}
