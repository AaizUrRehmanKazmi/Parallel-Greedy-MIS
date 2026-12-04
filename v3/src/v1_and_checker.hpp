#pragma once

#include "mis_interface.hpp"

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

namespace mis::test {

// Builds a validated symmetric simple CSRGraph from an edge list.
inline CSRGraph build_csr_from_edges(uint32_t n, const std::vector<std::pair<uint32_t, uint32_t>>& raw_edges) {
    std::vector<std::pair<uint32_t, uint32_t>> dir_edges;
    dir_edges.reserve(raw_edges.size() * 2);
    for (const auto& [u, v] : raw_edges) {
        if (u == v || u >= n || v >= n) continue;
        dir_edges.emplace_back(u, v);
        dir_edges.emplace_back(v, u);
    }
    std::sort(dir_edges.begin(), dir_edges.end());
    dir_edges.erase(std::unique(dir_edges.begin(), dir_edges.end()), dir_edges.end());

    CSRGraph g;
    g.n = n;
    g.m = dir_edges.size() / 2;
    g.row_ptr.assign(static_cast<size_t>(n) + 1, 0);
    g.col_idx.resize(dir_edges.size());
    for (const auto& [u, v] : dir_edges) {
        ++g.row_ptr[static_cast<size_t>(u) + 1];
    }
    for (uint32_t i = 0; i < n; ++i) {
        g.row_ptr[static_cast<size_t>(i) + 1] += g.row_ptr[i];
    }
    std::vector<uint64_t> cursor = g.row_ptr;
    for (const auto& [u, v] : dir_edges) {
        g.col_idx[cursor[u]++] = v;
    }
    return g;
}

// Sequential greedy MIS baseline (V1 ground truth).
inline std::vector<uint8_t> mis_v1_sequential(const CSRGraph& g, const std::vector<uint32_t>& prio) {
    const uint32_t n = g.n;
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return prio[a] < prio[b];
    });

    std::vector<uint8_t> mis(n, 0);
    std::vector<uint8_t> blocked(n, 0);
    for (uint32_t u : order) {
        if (blocked[u]) continue;
        mis[u] = 1;
        for (uint64_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
            blocked[g.col_idx[e]] = 1;
        }
    }
    return mis;
}

// Verifies independence, maximality, and exact match against V1.
inline bool check_mis(
    const CSRGraph& g,
    const std::vector<uint8_t>& candidate,
    const std::vector<uint8_t>& v1_truth,
    const char*& fail_reason) {
    if (candidate.size() != g.n || v1_truth.size() != g.n) {
        fail_reason = "size mismatch";
        return false;
    }
    for (uint32_t u = 0; u < g.n; ++u) {
        if (candidate[u] != 0 && candidate[u] != 1) {
            fail_reason = "non-binary entry";
            return false;
        }
        bool has_in_neighbor = false;
        for (uint64_t e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
            const uint32_t v = g.col_idx[e];
            if (candidate[u] == 1 && candidate[v] == 1) {
                fail_reason = "independence violated";
                return false;
            }
            if (candidate[v] == 1) {
                has_in_neighbor = true;
            }
        }
        if (candidate[u] == 0 && !has_in_neighbor) {
            fail_reason = "maximality violated";
            return false;
        }
        if (candidate[u] != v1_truth[u]) {
            fail_reason = "exact match with V1 failed";
            return false;
        }
    }
    fail_reason = "ok";
    return true;
}

inline std::vector<uint32_t> make_random_priorities(uint32_t n, uint64_t seed) {
    std::vector<uint32_t> prio(n);
    std::iota(prio.begin(), prio.end(), 0);
    std::mt19937_64 rng(seed);
    std::shuffle(prio.begin(), prio.end(), rng);
    return prio;
}

inline CSRGraph gen_path(uint32_t n) {
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    if (n > 1) edges.reserve(n - 1);
    for (uint32_t i = 0; i + 1 < n; ++i) {
        edges.emplace_back(i, i + 1);
    }
    return build_csr_from_edges(n, edges);
}

inline CSRGraph gen_grid(uint32_t rows, uint32_t cols) {
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    edges.reserve(static_cast<size_t>(rows) * cols * 2);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const uint32_t u = r * cols + c;
            if (r + 1 < rows) edges.emplace_back(u, (r + 1) * cols + c);
            if (c + 1 < cols) edges.emplace_back(u, r * cols + (c + 1));
        }
    }
    return build_csr_from_edges(rows * cols, edges);
}

inline CSRGraph gen_erdos_renyi(uint32_t n, uint64_t m_target, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<uint32_t> dist(0, n - 1);
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    edges.reserve(m_target);
    for (uint64_t i = 0; i < m_target; ++i) {
        const uint32_t u = dist(rng);
        const uint32_t v = dist(rng);
        if (u != v) edges.emplace_back(u, v);
    }
    return build_csr_from_edges(n, edges);
}

inline CSRGraph gen_rmat_like(uint32_t log2_n, uint64_t m_target, uint64_t seed) {
    const uint32_t n = 1u << log2_n;
    std::mt19937_64 rng(seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    edges.reserve(m_target);
    // Standard R-MAT quadrant probabilities (a=0.57, b=0.19, c=0.19, d=0.05)
    for (uint64_t i = 0; i < m_target; ++i) {
        uint32_t u = 0, v = 0;
        for (uint32_t bit = 0; bit < log2_n; ++bit) {
            const double r = u01(rng);
            u <<= 1;
            v <<= 1;
            if (r < 0.57) {
                // (0, 0)
            } else if (r < 0.76) {
                v |= 1;  // (0, 1)
            } else if (r < 0.95) {
                u |= 1;  // (1, 0)
            } else {
                u |= 1;
                v |= 1;  // (1, 1)
            }
        }
        if (u != v) edges.emplace_back(u, v);
    }
    return build_csr_from_edges(n, edges);
}

inline CSRGraph gen_star(uint32_t n) {
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    for (uint32_t i = 1; i < n; ++i) {
        edges.emplace_back(0, i);
    }
    return build_csr_from_edges(n, edges);
}

inline CSRGraph gen_complete(uint32_t n) {
    std::vector<std::pair<uint32_t, uint32_t>> edges;
    edges.reserve(static_cast<size_t>(n) * (n - 1) / 2);
    for (uint32_t i = 0; i < n; ++i) {
        for (uint32_t j = i + 1; j < n; ++j) {
            edges.emplace_back(i, j);
        }
    }
    return build_csr_from_edges(n, edges);
}

}  // namespace mis::test
