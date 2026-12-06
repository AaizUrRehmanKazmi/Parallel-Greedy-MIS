// E1 correctness suite: tiny hand-built graphs + thousands of random small graphs,
// every variant, thread counts 1..8, repeated runs. Any lost/duplicated wake-up shows up as a mismatch.
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>

#include "checker.hpp"
#include "mis.hpp"

using namespace std;
typedef pair<uint32_t, uint32_t> Edge;

static long failures = 0, checks = 0, stub_runs = 0;

// Independent oracle for V1 (sequential) itself: greedy on an adjacency MATRIX (different data structure and code path).
static MisResult oracle_matrix(const CSR& g, const vector<uint32_t>& pi) {
    uint32_t n = g.n;
    vector<vector<char>> A(n, vector<char>(n, 0));
    for (uint32_t v = 0; v < n; ++v)
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) A[v][g.adj[e]] = 1;
    vector<uint32_t> ord(n);
    for (uint32_t v = 0; v < n; ++v) ord[pi[v]] = v;
    MisResult in(n, 0);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t v = ord[i];
        bool ok = true;
        for (uint32_t u = 0; u < n && ok; ++u) if (in[u] && A[v][u]) ok = false;
        in[v] = ok;
    }
    return in;
}

static void run_case(const string& name, const CSR& g, const vector<uint32_t>& pi, int repeats) {
    Params p0; Stats s;
    MisResult ref = mis_v1(g, pi, p0, s);
    string why;
    if (g.n <= 300 && oracle_matrix(g, pi) != ref) { printf("FAIL %s: V1 (sequential) differs from the matrix oracle\n", name.c_str()); ++failures; }
    if (!check_valid(g, ref, &why)) { printf("FAIL %s: V1 (sequential) invalid (%s)\n", name.c_str(), why.c_str()); ++failures; }
    for (const Variant& v : variants()) {
        if (!v.parallel) continue;
        // rounds must be deterministic for THIS variant (same value regardless of thread count or
        // repeat) -- that is the actual invariant: each variant has its own round-progress definition
        // (v2 can resolve a vertex as soon as it finds one IN blocker while rescanning, so its round
        // count is its own scan-order-dependent convergence speed, not a universal graph quantity), so
        // rounds is not compared ACROSS variants, only against itself.
        long rounds_ref = -1;
        for (int T : {1, 2, 4, 8}) {
            for (int r = 0; r < repeats; ++r) {
                Params P; P.threads = T;
                MisResult out = v.fn(g, pi, P, s);
                ++checks;
                if (s.is_stub) ++stub_runs;
                else if (g.n > 0) {
                    if (rounds_ref < 0) rounds_ref = (long)s.rounds;
                    else if ((long)s.rounds != rounds_ref) {
                        printf("FAIL %s: %s threads=%d rounds %lu != %ld (own reference)\n", name.c_str(), v.name, T,
                               (unsigned long)s.rounds, rounds_ref);
                        ++failures;
                    }
                }
                if (out != ref || !check_valid(g, out, &why)) {
                    printf("FAIL %s: %s threads=%d run=%d\n", name.c_str(), v.name, T, r);
                    ++failures;
                }
            }
        }
    }
}

static vector<uint32_t> rand_perm(uint32_t n, mt19937_64& r) {
    vector<uint32_t> pi(n);
    for (uint32_t i = 0; i < n; ++i) pi[i] = i;
    shuffle(pi.begin(), pi.end(), r);
    return pi;
}

int main(int argc, char** argv) {
    int trials = argc > 1 ? atoi(argv[1]) : 2000;
    mt19937_64 rng(12345);

    // hand-built graphs
    for (uint32_t n : {1u, 2u, 5u}) {  // isolated vertices
        CSR g = build_csr(n, {});
        run_case("isolated" + to_string(n), g, rand_perm(n, rng), 5);
    }
    {   // path A-B-C-D-E-F with the proposal's worked example: A=0..F=5, C=1,A=2,E=3,B=4,F=5,D=6
        CSR g = gen_path(6, false);
        vector<uint32_t> pi = {1, 3, 0, 5, 2, 4};  // pi[A]=1 (rank 2), pi[B]=3, pi[C]=0, pi[D]=5, pi[E]=2, pi[F]=4
        Params P; Stats s;
        MisResult r = mis_v1(g, pi, P, s);
        bool ok = r[0] && !r[1] && r[2] && !r[3] && r[4] && !r[5];  // {A,C,E}
        if (!ok) { printf("FAIL worked example V1 (sequential)\n"); ++failures; }
        run_case("worked_example", g, pi, 20);
    }
    for (uint32_t n : {7u, 33u}) {
        run_case("path" + to_string(n), gen_path(n, false), rand_perm(n, rng), 5);
        run_case("ring" + to_string(n), gen_path(n, true), rand_perm(n, rng), 5);
        vector<Edge> star, clique;
        for (uint32_t v = 1; v < n; ++v) star.emplace_back(0, v);
        for (uint32_t u = 0; u < n; ++u) for (uint32_t v = u + 1; v < n; ++v) clique.emplace_back(u, v);
        run_case("star" + to_string(n), build_csr(n, star), rand_perm(n, rng), 5);
        run_case("clique" + to_string(n), build_csr(n, clique), rand_perm(n, rng), 5);
    }
    {   // disconnected: two triangles + isolated
        CSR g = build_csr(7, {{0, 1}, {1, 2}, {0, 2}, {3, 4}, {4, 5}, {3, 5}});
        run_case("two_triangles", g, rand_perm(7, rng), 5);
    }
    {   // self loops and duplicates are removed by the loader
        CSR g = build_csr(4, {{0, 0}, {0, 1}, {1, 0}, {1, 2}, {1, 2}, {2, 3}});
        if (g.m() != 3) { printf("FAIL build_csr dedupe (m=%llu)\n", (unsigned long long)g.m()); ++failures; }
        run_case("dedupe", g, rand_perm(4, rng), 5);
    }
    // random small graphs (n <= 50) with random priorities
    for (int t = 0; t < trials; ++t) {
        uint32_t n = 1 + rng() % 50;
        double p = (rng() % 100) / 100.0 * 0.5;
        vector<Edge> e;
        for (uint32_t u = 0; u < n; ++u)
            for (uint32_t v = u + 1; v < n; ++v)
                if ((rng() % 10000) / 10000.0 < p) e.emplace_back(u, v);
        run_case("random#" + to_string(t), build_csr(n, e), rand_perm(n, rng), 2);
    }
    // a few medium graphs for race detection at higher parallelism
    for (int t = 0; t < 5; ++t) {
        CSR g = gen_rmat(12, 16, 100 + t);
        run_case("rmat12#" + to_string(t), g, make_priorities(g, "random", t), 10);
        CSR h = gen_er(5000, 10, 200 + t);
        run_case("er5000#" + to_string(t), h, make_priorities(h, "degdesc", t), 10);
    }
    printf("%ld checks, %ld failures\n", checks, failures);
    if (stub_runs) printf("NOTE: %ld runs used placeholder (stub) variants that are not implemented yet\n", stub_runs);
    return failures ? 1 : 0;
}
