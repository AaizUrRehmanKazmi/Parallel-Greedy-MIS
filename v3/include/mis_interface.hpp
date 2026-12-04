#pragma once

#include <cstdint>
#include <vector>

namespace mis {

// Symmetric Compressed Sparse Row (CSR) representation of an undirected simple graph
// (no self-loops, no duplicate edges).
struct CSRGraph {
    uint32_t n = 0;                 // Number of vertices [0, n)
    uint64_t m = 0;                 // Number of undirected edges (col_idx.size() == 2 * m)
    std::vector<uint64_t> row_ptr;  // Size n + 1
    std::vector<uint32_t> col_idx;  // Size 2 * m
};

// Performance and work counters required by the shared CSV output format.
struct Stats {
    uint64_t rounds = 0;      // Number of phase-parallel wake-up rounds
    uint64_t edge_exams = 0;  // Total directed dependent-edge examinations
    double setup_ms = 0.0;    // Reverse-edge index + TAS-tree construction time (ms)
    double solve_ms = 0.0;    // Wake-up traversal time (ms)
};

// Shared function signature for all MIS implementations (V1..V4):
// Takes a symmetric CSR graph, distinct priority ranks (smaller rank = higher priority),
// a thread count, and a Stats object; returns a 0/1 vector of length g.n marking the MIS.
std::vector<uint8_t> mis_v3_tas_tree(
    const CSRGraph& g,
    const std::vector<uint32_t>& prio,
    int num_threads,
    Stats& stats);

}  // namespace mis
