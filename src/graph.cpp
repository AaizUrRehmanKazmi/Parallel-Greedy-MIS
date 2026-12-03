#include "graph.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>

using namespace std;
typedef pair<uint32_t, uint32_t> Edge;

CSR build_csr(uint32_t n, const vector<Edge>& e) {
    CSR g;
    g.n = n;
    vector<uint64_t> off(n + 1, 0);
    for (const auto& p : e)
        if (p.first != p.second) { off[p.first + 1]++; off[p.second + 1]++; }
    for (uint32_t i = 0; i < n; ++i) off[i + 1] += off[i];
    vector<uint32_t> adj(off[n]);
    vector<uint64_t> pos(off.begin(), off.end() - 1);
    for (const auto& p : e)
        if (p.first != p.second) { adj[pos[p.first]++] = p.second; adj[pos[p.second]++] = p.first; }

    vector<uint64_t> nd(n);
#pragma omp parallel for schedule(dynamic, 1024)
    for (long v = 0; v < (long)n; ++v) {
        auto b = adj.begin() + off[v], en = adj.begin() + off[v + 1];
        sort(b, en);
        nd[v] = unique(b, en) - b;
    }
    g.off.assign(n + 1, 0);
    for (uint32_t v = 0; v < n; ++v) g.off[v + 1] = g.off[v] + nd[v];
    g.adj.resize(g.off[n]);
#pragma omp parallel for schedule(static)
    for (long v = 0; v < (long)n; ++v)
        copy(adj.begin() + off[v], adj.begin() + off[v] + nd[v], g.adj.begin() + g.off[v]);
    return g;
}

CSR load_edge_list(const string& path, bool compact) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw runtime_error("cannot open " + path + " (see scripts/download_data.sh)");
    fseek(f, 0, SEEK_END);
    size_t sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    string buf(sz, '\0');
    if (sz && fread(&buf[0], 1, sz, f) != sz) { fclose(f); throw runtime_error("read failed: " + path); }
    fclose(f);

    vector<Edge> e;
    uint64_t mx = 0;
    bool any = false;
    size_t i = 0;
    auto skip_line = [&] { while (i < sz && buf[i] != '\n') ++i; if (i < sz) ++i; };
    while (i < sz) {
        char c = buf[i];
        if (c == '#' || c == '%') { skip_line(); continue; }
        if (c < '0' || c > '9') { ++i; continue; }   // blank space, '\r', '\n'
        uint64_t a = 0, b = 0;
        while (i < sz && buf[i] >= '0' && buf[i] <= '9') a = a * 10 + (buf[i++] - '0');
        while (i < sz && (buf[i] == ' ' || buf[i] == '\t' || buf[i] == ',')) ++i;
        if (i >= sz || buf[i] < '0' || buf[i] > '9') { skip_line(); continue; }  // malformed line
        while (i < sz && buf[i] >= '0' && buf[i] <= '9') b = b * 10 + (buf[i++] - '0');
        if (a >= 0xFFFFFFFEULL || b >= 0xFFFFFFFEULL) throw runtime_error("vertex id does not fit in 32 bits");
        e.emplace_back((uint32_t)a, (uint32_t)b);
        mx = max(mx, max(a, b));
        any = true;
        skip_line();
    }
    string().swap(buf);  // free the text buffer before building the CSR
    if (!any) return CSR{};
    if (!compact) return build_csr((uint32_t)(mx + 1), e);

    vector<uint32_t> remap(mx + 1, 0xFFFFFFFFu);
    for (const auto& p : e) { remap[p.first] = 0; remap[p.second] = 0; }   // mark used ids
    uint32_t k = 0;
    for (uint64_t id = 0; id <= mx; ++id)
        if (remap[id] == 0) remap[id] = k++;
    for (auto& p : e) { p.first = remap[p.first]; p.second = remap[p.second]; }
    return build_csr(k, e);
}

static const char MAGIC[8] = {'M', 'I', 'S', 'C', 'S', 'R', '0', '1'};

bool save_csr(const CSR& g, const string& path) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return false;
    uint64_t na = g.adj.size();
    bool ok = fwrite(MAGIC, 1, 8, f) == 8 && fwrite(&g.n, 4, 1, f) == 1 && fwrite(&na, 8, 1, f) == 1 &&
              (g.n == 0 || fwrite(g.off.data(), 8, g.n + 1, f) == (size_t)g.n + 1) &&
              (na == 0 || fwrite(g.adj.data(), 4, na, f) == na);
    return fclose(f) == 0 && ok;
}

CSR load_csr(const string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw runtime_error("cannot open " + path);
    char mg[8];
    CSR g;
    uint64_t na = 0;
    if (fread(mg, 1, 8, f) != 8 || memcmp(mg, MAGIC, 8) != 0) { fclose(f); throw runtime_error("not a .csr cache: " + path); }
    if (fread(&g.n, 4, 1, f) != 1 || fread(&na, 8, 1, f) != 1) { fclose(f); throw runtime_error("truncated: " + path); }
    if (g.n > 0) {
        g.off.resize((size_t)g.n + 1);
        if (fread(g.off.data(), 8, g.n + 1, f) != (size_t)g.n + 1) { fclose(f); throw runtime_error("truncated: " + path); }
    } else g.off.assign(1, 0);
    g.adj.resize(na);
    if (na && fread(g.adj.data(), 4, na, f) != na) { fclose(f); throw runtime_error("truncated: " + path); }
    fclose(f);
    if (g.off.back() != na) throw runtime_error("corrupt cache: " + path);
    return g;
}

bool validate_csr(const CSR& g, string* why) {
    auto fail = [&](const string& m) { if (why) *why = m; return false; };
    if (g.off.size() != (size_t)g.n + 1) return fail("off has wrong size");
    if (g.off[0] != 0 || g.off[g.n] != g.adj.size()) return fail("off endpoints wrong");
    for (uint32_t v = 0; v < g.n; ++v) {
        if (g.off[v] > g.off[v + 1]) return fail("off not monotone at " + to_string(v));
        for (uint64_t k = g.off[v]; k < g.off[v + 1]; ++k) {
            uint32_t u = g.adj[k];
            if (u >= g.n) return fail("neighbour out of range at " + to_string(v));
            if (u == v) return fail("self loop at " + to_string(v));
            if (k > g.off[v] && g.adj[k - 1] >= u) return fail("list not strictly sorted at " + to_string(v));
            if (!binary_search(g.adj.begin() + g.off[u], g.adj.begin() + g.off[u + 1], v))
                return fail("edge " + to_string(v) + "-" + to_string(u) + " not symmetric");
        }
    }
    return true;
}

GraphStats graph_stats(const CSR& g) {
    GraphStats s;
    s.n = g.n; s.m = g.m();
    if (g.n == 0) return s;
    vector<uint32_t> d(g.n);
    for (uint32_t v = 0; v < g.n; ++v) {
        d[v] = g.deg(v);
        if (d[v] == 0) s.isolated++;
        if (d[v] >= 1000) s.hubs_1k++;
    }
    s.avg_deg = 2.0 * s.m / g.n;
    sort(d.begin(), d.end());
    s.max_deg = d.back();
    s.p50 = d[g.n / 2];
    s.p99 = d[(size_t)(g.n * 0.99)];
    return s;
}

