#pragma once
// Symmetric CSR graph, generators, SNAP loader and priority generators.
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

struct CSR {
    uint32_t n = 0;
    std::vector<uint64_t> off;   // size n+1
    std::vector<uint32_t> adj;   // sorted neighbour lists, symmetric, no self loops, no duplicates
    uint64_t m() const { return adj.size() / 2; }          // undirected edges
    uint32_t deg(uint32_t v) const { return (uint32_t)(off[v + 1] - off[v]); }
};

// Symmetrize, drop self loops and duplicate edges, sort neighbour lists.
CSR build_csr(uint32_t n, const std::vector<std::pair<uint32_t, uint32_t>>& edges);

// SNAP style text edge list ('#'/'%' comment lines, any whitespace or comma separator, extra columns
// ignored). Directed lists are symmetrized. With compact=true vertex ids are relabelled to 0..k-1 in
// increasing id order (only ids that appear in an edge), so n equals the dataset's node count.
CSR load_edge_list(const std::string& path, bool compact = true);

// Binary cache (.csr): header + offsets + adjacency. Loads in a fraction of the text parse time.
bool save_csr(const CSR& g, const std::string& path);
CSR load_csr(const std::string& path);   // throws on bad magic / truncated file

// Structural check used by the loader tests: sorted lists, no self loops/duplicates, symmetric.
bool validate_csr(const CSR& g, std::string* why = nullptr);

struct GraphStats {
    uint32_t n = 0; uint64_t m = 0; double avg_deg = 0;
    uint32_t max_deg = 0, p50 = 0, p99 = 0, isolated = 0;
    uint32_t hubs_1k = 0;   // vertices with degree >= 1000 (hub-contention candidates, H2/C2)
};
GraphStats graph_stats(const CSR& g);

// ---- implemented in gen.cpp ----
CSR gen_er(uint32_t n, double avg_deg, uint64_t seed);
CSR gen_rmat(int scale, double avg_deg, uint64_t seed);   // a=.57 b=.19 c=.19 d=.05
CSR gen_grid(uint32_t rows, uint32_t cols);
CSR gen_path(uint32_t n, bool ring);

// Spec strings: er:<n>:<avgdeg>  rmat:<scale>:<avgdeg>  grid:<rows>:<cols>
//               path:<n>  ring:<n>  file:<text edge list>  bin:<cache.csr>  (file:x.csr also works)
CSR make_graph(const std::string& spec, uint64_t seed);

// ---- implemented in prio.cpp ----
// pi[v] = position of v in the greedy order (smaller = earlier = higher priority), a permutation.
// order: random | identity | degdesc
std::vector<uint32_t> make_priorities(const CSR& g, const std::string& order, uint64_t seed);
