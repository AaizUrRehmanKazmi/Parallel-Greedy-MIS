// Synthetic graph generators (Erdos-Renyi, R-MAT, grid, path/ring) and the graph spec parser used by --graph.
#include <random>
#include <sstream>
#include <stdexcept>
#include "graph.hpp"

using namespace std;
typedef pair<uint32_t, uint32_t> Edge;

CSR gen_er(uint32_t n, double avg_deg, uint64_t seed) {
    mt19937_64 r(seed);
    uint64_t m = (uint64_t)(n * avg_deg / 2.0);
    vector<Edge> e;
    e.reserve(m);
    for (uint64_t i = 0; i < m; ++i) e.emplace_back((uint32_t)(r() % n), (uint32_t)(r() % n));
    return build_csr(n, e);
}

CSR gen_rmat(int scale, double avg_deg, uint64_t seed) {
    const double a = 0.57, b = 0.19, c = 0.19;
    uint32_t n = 1u << scale;
    mt19937_64 r(seed);
    uniform_real_distribution<double> U(0.0, 1.0);
    uint64_t m = (uint64_t)(n * avg_deg / 2.0);
    vector<Edge> e;
    e.reserve(m);
    for (uint64_t k = 0; k < m; ++k) {
        uint32_t u = 0, v = 0;
        for (int bit = 0; bit < scale; ++bit) {
            double x = U(r);
            if (x < a) {}
            else if (x < a + b) v |= 1u << bit;
            else if (x < a + b + c) u |= 1u << bit;
            else { u |= 1u << bit; v |= 1u << bit; }
        }
        e.emplace_back(u, v);
    }
    return build_csr(n, e);
}

CSR gen_grid(uint32_t R, uint32_t C) {
    vector<Edge> e;
    for (uint32_t i = 0; i < R; ++i)
        for (uint32_t j = 0; j < C; ++j) {
            uint32_t v = i * C + j;
            if (j + 1 < C) e.emplace_back(v, v + 1);
            if (i + 1 < R) e.emplace_back(v, v + C);
        }
    return build_csr(R * C, e);
}

CSR gen_path(uint32_t n, bool ring) {
    vector<Edge> e;
    for (uint32_t v = 0; v + 1 < n; ++v) e.emplace_back(v, v + 1);
    if (ring && n > 2) e.emplace_back(n - 1, 0);
    return build_csr(n, e);
}

CSR make_graph(const string& spec, uint64_t seed) {
    if (spec.rfind("bin:", 0) == 0) return load_csr(spec.substr(4));
    if (spec.rfind("file:", 0) == 0) {
        string path = spec.substr(5);
        if (path.size() > 4 && path.compare(path.size() - 4, 4, ".csr") == 0) return load_csr(path);
        return load_edge_list(path);
    }
    vector<string> t;
    stringstream ss(spec);
    string tok;
    while (getline(ss, tok, ':')) t.push_back(tok);
    if (t.empty()) throw runtime_error("empty graph spec");
    auto need = [&](size_t k) { if (t.size() < k) throw runtime_error("bad graph spec: " + spec); };
    if (t[0] == "er")   { need(3); return gen_er((uint32_t)stoul(t[1]), stod(t[2]), seed); }
    if (t[0] == "rmat") { need(3); return gen_rmat(stoi(t[1]), stod(t[2]), seed); }
    if (t[0] == "grid") { need(3); return gen_grid((uint32_t)stoul(t[1]), (uint32_t)stoul(t[2])); }
    if (t[0] == "path") { need(2); return gen_path((uint32_t)stoul(t[1]), false); }
    if (t[0] == "ring") { need(2); return gen_path((uint32_t)stoul(t[1]), true); }
    throw runtime_error("unknown graph spec: " + spec);
}

