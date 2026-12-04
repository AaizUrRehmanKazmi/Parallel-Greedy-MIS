#include "v3_tas_tree.hpp"

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <vector>

namespace mis {
namespace {

enum VertexStatus : uint8_t {
    UNKNOWN = 0,
    IN_MIS = 1,
    EXCLUDED = 2
};

struct WorkChunk {
    uint32_t u;
    uint64_t begin;
    uint64_t end;
};

constexpr uint64_t kEdgeChunkSize = 512;

inline uint32_t next_pow2_u32(uint32_t x) {
    if (x <= 1) return 1;
    uint32_t p = 1;
    while (p < x) {
        p <<= 1;
    }
    return p;
}

inline uint64_t push_vertex_work(
    uint32_t v,
    const std::vector<uint64_t>& out_ptr,
    std::vector<WorkChunk>& buf) {
    const uint64_t begin = out_ptr[v];
    const uint64_t end = out_ptr[v + 1];
    if (begin == end) return 0;

    const uint64_t deg = end - begin;
    if (deg <= kEdgeChunkSize) {
        buf.push_back({v, begin, end});
        return deg;
    }
    for (uint64_t pos = begin; pos < end; pos += kEdgeChunkSize) {
        const uint64_t chunk_end = std::min(pos + kEdgeChunkSize, end);
        buf.push_back({v, pos, chunk_end});
    }
    return deg;
}

// Climbs the padded heap-style TAS tree from `leaf_idx` toward root `1`.
// Returns true iff this thread is the unique thread that completed all blockers
// by winning the test-and-set at the root (idx == 1).
inline bool climb_tas_tree(std::atomic<uint8_t>* tree, uint32_t leaf_idx) {
    uint32_t idx = leaf_idx;
    while (true) {
        const uint8_t prev = tree[idx].exchange(1, std::memory_order_seq_cst);
        if (prev != 0) {
            return false;  // Lost race at internal node; winner handles parent.
        }
        if (idx == 1) {
            return true;   // Reached and claimed the root: all blockers finished.
        }
        // seq_cst prevents store-buffering between sibling writes and reads.
        if (tree[idx ^ 1].load(std::memory_order_seq_cst) == 0) {
            return false;  // Sibling subtree not finished yet.
        }
        idx >>= 1;
    }
}

// Processes a single work chunk [wc.begin, wc.end) for decided vertex wc.u.
inline void process_work_chunk(
    const WorkChunk& wc,
    std::atomic<uint8_t>* status,
    const std::vector<uint32_t>& out_col,
    const std::vector<uint32_t>& out_leaf,
    const std::vector<uint64_t>& out_ptr,
    const std::vector<uint64_t>& tas_base,
    std::atomic<uint8_t>* tas_trees,
    std::vector<WorkChunk>& local_buf,
    uint64_t& local_next_edges) {
    const uint32_t u = wc.u;
    const uint8_t u_state = status[u].load(std::memory_order_relaxed);

    if (u_state == IN_MIS) {
        // Any IN_MIS blocker immediately excludes all its dependents.
        for (uint64_t e = wc.begin; e < wc.end; ++e) {
            const uint32_t v = out_col[e];
            if (status[v].load(std::memory_order_relaxed) == EXCLUDED) {
                continue;
            }
            uint8_t expected = UNKNOWN;
            if (status[v].compare_exchange_strong(
                    expected, EXCLUDED, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                local_next_edges += push_vertex_work(v, out_ptr, local_buf);
            }
        }
    } else {
        // u is EXCLUDED: notify each dependent's TAS tree at its assigned leaf.
        for (uint64_t e = wc.begin; e < wc.end; ++e) {
            const uint32_t v = out_col[e];
            if (status[v].load(std::memory_order_acquire) == EXCLUDED) {
                continue;  // Already excluded by another IN_MIS blocker.
            }
            std::atomic<uint8_t>* tree = tas_trees + tas_base[v];
            if (climb_tas_tree(tree, out_leaf[e])) {
                uint8_t expected = UNKNOWN;
                if (status[v].compare_exchange_strong(
                        expected, IN_MIS, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    local_next_edges += push_vertex_work(v, out_ptr, local_buf);
                }
            }
        }
    }
}

void merge_thread_worklists(
    std::vector<std::vector<WorkChunk>>& thread_bufs,
    std::vector<WorkChunk>& out,
    int num_threads) {
    std::vector<size_t> offsets(static_cast<size_t>(num_threads) + 1, 0);
    for (int t = 0; t < num_threads; ++t) {
        offsets[static_cast<size_t>(t) + 1] =
            offsets[static_cast<size_t>(t)] + thread_bufs[static_cast<size_t>(t)].size();
    }
    const size_t total = offsets[static_cast<size_t>(num_threads)];
    out.resize(total);
    if (total == 0) return;

    if (total < 4096 || num_threads == 1) {
        for (int t = 0; t < num_threads; ++t) {
            const auto& src = thread_bufs[static_cast<size_t>(t)];
            std::copy(src.begin(), src.end(), out.begin() + static_cast<std::ptrdiff_t>(offsets[static_cast<size_t>(t)]));
        }
    } else {
        #pragma omp parallel num_threads(num_threads)
        {
            const int tid = omp_get_thread_num();
            const auto& src = thread_bufs[static_cast<size_t>(tid)];
            std::copy(src.begin(), src.end(), out.begin() + static_cast<std::ptrdiff_t>(offsets[static_cast<size_t>(tid)]));
        }
    }
}

}  // namespace

std::vector<uint8_t> mis_v3_tas_tree(
    const CSRGraph& g,
    const std::vector<uint32_t>& prio,
    int num_threads,
    Stats& stats) {
    stats = Stats{};
    const uint32_t n = g.n;
    if (n == 0) {
        return {};
    }
    if (num_threads < 1) {
        num_threads = 1;
    }

    using Clock = std::chrono::steady_clock;
    const auto t_setup_start = Clock::now();

    // 1. Count blockers (in_deg) and dependents (out_deg) per vertex.
    std::vector<uint32_t> in_deg(n, 0);
    std::vector<uint32_t> out_deg(n, 0);

    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 256) if(num_threads > 1 && n >= 2048)
    for (int64_t vi = 0; vi < static_cast<int64_t>(n); ++vi) {
        const uint32_t v = static_cast<uint32_t>(vi);
        const uint32_t pv = prio[v];
        uint32_t ind = 0;
        uint32_t outd = 0;
        const uint64_t row_begin = g.row_ptr[v];
        const uint64_t row_end = g.row_ptr[v + 1];
        for (uint64_t e = row_begin; e < row_end; ++e) {
            const uint32_t u = g.col_idx[e];
            if (prio[u] < pv) {
                ++ind;
            } else {
                ++outd;
            }
        }
        in_deg[v] = ind;
        out_deg[v] = outd;
    }

    // 2. Prefix sums for directed dependent CSR (out_ptr) and flat TAS-tree offsets.
    std::vector<uint64_t> out_ptr(static_cast<size_t>(n) + 1, 0);
    std::vector<uint64_t> tas_base(n, 0);
    std::vector<uint32_t> tas_L(n, 0);
    uint64_t total_tas_nodes = 0;

    for (uint32_t v = 0; v < n; ++v) {
        out_ptr[v + 1] = out_ptr[v] + out_deg[v];
        if (in_deg[v] > 0) {
            const uint32_t L = next_pow2_u32(in_deg[v]);
            tas_L[v] = L;
            tas_base[v] = total_tas_nodes;
            total_tas_nodes += static_cast<uint64_t>(2) * L;
        }
    }

    const uint64_t total_dir_edges = out_ptr[n];
    std::vector<uint32_t> out_col(total_dir_edges);
    std::vector<uint32_t> out_leaf(total_dir_edges);

    std::unique_ptr<std::atomic<uint64_t>[]> out_write_pos(new std::atomic<uint64_t>[n]);
    #pragma omp parallel for num_threads(num_threads) schedule(static) if(num_threads > 1 && n >= 2048)
    for (int64_t vi = 0; vi < static_cast<int64_t>(n); ++vi) {
        out_write_pos[static_cast<size_t>(vi)].store(out_ptr[static_cast<size_t>(vi)], std::memory_order_relaxed);
    }

    std::unique_ptr<std::atomic<uint8_t>[]> tas_trees;
    if (total_tas_nodes > 0) {
        tas_trees.reset(new std::atomic<uint8_t>[total_tas_nodes]);
    }

    // 3. Build each vertex's padded TAS tree and populate the reverse-edge index.
    #pragma omp parallel for num_threads(num_threads) schedule(dynamic, 256) if(num_threads > 1 && n >= 2048)
    for (int64_t vi = 0; vi < static_cast<int64_t>(n); ++vi) {
        const uint32_t v = static_cast<uint32_t>(vi);
        const uint32_t k = in_deg[v];
        if (k == 0) continue;

        const uint32_t L = tas_L[v];
        const uint64_t base = tas_base[v];
        std::atomic<uint8_t>* tree = tas_trees.get() + base;

        tree[0].store(0, std::memory_order_relaxed);
        for (uint32_t i = 0; i < k; ++i) {
            tree[L + i].store(0, std::memory_order_relaxed);
        }
        for (uint32_t i = k; i < L; ++i) {
            tree[L + i].store(1, std::memory_order_relaxed);  // Padding leaves set to 1.
        }
        // Bottom-up init: internal nodes whose children are both padding 1s become 1.
        for (uint32_t i = L - 1; i >= 1; --i) {
            const uint8_t left = tree[2 * i].load(std::memory_order_relaxed);
            const uint8_t right = tree[2 * i + 1].load(std::memory_order_relaxed);
            tree[i].store(static_cast<uint8_t>(left & right), std::memory_order_relaxed);
        }

        // Map each blocker u of v to its unique leaf in v's TAS tree.
        const uint32_t pv = prio[v];
        const uint64_t row_begin = g.row_ptr[v];
        const uint64_t row_end = g.row_ptr[v + 1];
        uint32_t local_rank = 0;
        for (uint64_t e = row_begin; e < row_end; ++e) {
            const uint32_t u = g.col_idx[e];
            if (prio[u] < pv) {
                const uint32_t leaf_pos = L + local_rank++;
                const uint64_t pos = out_write_pos[u].fetch_add(1, std::memory_order_relaxed);
                out_col[pos] = v;
                out_leaf[pos] = leaf_pos;
            }
        }
    }

    const auto t_setup_end = Clock::now();
    stats.setup_ms = std::chrono::duration<double, std::milli>(t_setup_end - t_setup_start).count();

    const auto t_solve_start = Clock::now();

    // 4. Initialize status array and Round 0 frontier (all vertices with 0 blockers).
    std::unique_ptr<std::atomic<uint8_t>[]> status(new std::atomic<uint8_t>[n]);
    std::vector<std::vector<WorkChunk>> thread_bufs(static_cast<size_t>(num_threads));
    std::vector<WorkChunk> frontier;
    std::vector<WorkChunk> next_frontier;
    uint64_t frontier_edges = 0;

    if (num_threads == 1 || n < 2048) {
        for (uint32_t v = 0; v < n; ++v) {
            if (in_deg[v] == 0) {
                status[v].store(IN_MIS, std::memory_order_relaxed);
                frontier_edges += push_vertex_work(v, out_ptr, frontier);
            } else {
                status[v].store(UNKNOWN, std::memory_order_relaxed);
            }
        }
    } else {
        #pragma omp parallel num_threads(num_threads) reduction(+:frontier_edges)
        {
            const int tid = omp_get_thread_num();
            auto& local_buf = thread_bufs[static_cast<size_t>(tid)];
            local_buf.clear();

            #pragma omp for schedule(dynamic, 512)
            for (int64_t vi = 0; vi < static_cast<int64_t>(n); ++vi) {
                const uint32_t v = static_cast<uint32_t>(vi);
                if (in_deg[v] == 0) {
                    status[v].store(IN_MIS, std::memory_order_relaxed);
                    frontier_edges += push_vertex_work(v, out_ptr, local_buf);
                } else {
                    status[v].store(UNKNOWN, std::memory_order_relaxed);
                }
            }
        }
        merge_thread_worklists(thread_bufs, frontier, num_threads);
    }

    if (frontier.empty()) {
        // Edgeless graph (all vertices resolved in initial pass).
        stats.rounds = 1;
    }

    // 5. Phase-parallel wake-up loop (adaptive sequential fast-path vs. OpenMP worklist).
    uint64_t total_edge_exams = 0;
    while (!frontier.empty()) {
        ++stats.rounds;
        const size_t fsize = frontier.size();
        uint64_t next_frontier_edges = 0;

        if (num_threads == 1 || (fsize < 32 && frontier_edges < 2048)) {
            next_frontier.clear();
            total_edge_exams += frontier_edges;
            for (size_t i = 0; i < fsize; ++i) {
                process_work_chunk(
                    frontier[i],
                    status.get(),
                    out_col,
                    out_leaf,
                    out_ptr,
                    tas_base,
                    tas_trees.get(),
                    next_frontier,
                    next_frontier_edges);
            }
        } else {
            #pragma omp parallel num_threads(num_threads) reduction(+:total_edge_exams, next_frontier_edges)
            {
                const int tid = omp_get_thread_num();
                auto& local_buf = thread_bufs[static_cast<size_t>(tid)];
                local_buf.clear();

                #pragma omp for schedule(dynamic, 8)
                for (int64_t i = 0; i < static_cast<int64_t>(fsize); ++i) {
                    const WorkChunk wc = frontier[static_cast<size_t>(i)];
                    total_edge_exams += (wc.end - wc.begin);
                    process_work_chunk(
                        wc,
                        status.get(),
                        out_col,
                        out_leaf,
                        out_ptr,
                        tas_base,
                        tas_trees.get(),
                        local_buf,
                        next_frontier_edges);
                }
            }
            merge_thread_worklists(thread_bufs, next_frontier, num_threads);
        }

        frontier.swap(next_frontier);
        frontier_edges = next_frontier_edges;
    }

    stats.edge_exams = total_edge_exams;

    // 6. Materialize 0/1 MIS output vector.
    std::vector<uint8_t> mis_mask(n, 0);
    #pragma omp parallel for num_threads(num_threads) schedule(static) if(num_threads > 1 && n >= 2048)
    for (int64_t vi = 0; vi < static_cast<int64_t>(n); ++vi) {
        const uint32_t v = static_cast<uint32_t>(vi);
        mis_mask[v] = (status[v].load(std::memory_order_relaxed) == IN_MIS) ? 1 : 0;
    }

    const auto t_solve_end = Clock::now();
    stats.solve_ms = std::chrono::duration<double, std::milli>(t_solve_end - t_solve_start).count();

    return mis_mask;
}

}  // namespace mis
