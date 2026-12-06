// v3_tas.cpp -- OWNER: M2 -- STATUS: implemented
// Proposal name: "V3, the paper's TAS-tree wake-up" (Shen, Wan, Gu, Sun, SPAA 2022, Section 5.3, Fig. 4).
//
// Each vertex w with k = in_deg[w] earlier neighbours (pi[u] < pi[w]) is woken up when its
// blockers finish:
//   - k == 0 : no blockers; joins the MIS in Round 1.
//   - k == 1 : single blocker; if that blocker resolves OUT, w joins the MIS directly (no TAS tree).
//   - k >= 2 : padded heap-style binary TAS tree of 2*L 1-byte flags (L = next power of 2 >= k),
//              1-indexed (root = 1, leaves = L .. 2L-1). Real leaves L .. L+k-1 start at 0;
//              padding leaves L+k .. 2L-1 start at 1 and propagate upward via (left & right).
//
// When a decided vertex v visits each later neighbour w (pi[w] > pi[v]):
//   - If v is IN_MIS: w is excluded immediately via atomic CAS (UNKNOWN -> OUT_MIS), bypassing
//     w's TAS tree; the winning CAS thread enqueues w for the next round.
//   - If v is OUT_MIS: if w is not already OUT_MIS, v climbs w's TAS tree from its precomputed
//     reverse-edge leaf out_leaf[e] using __ATOMIC_SEQ_CST test-and-set + sibling check.
//     The unique thread reaching root 1 claims w (UNKNOWN -> IN_MIS) via CAS and enqueues w.
//
// Parallelism adaptations:
//   - High-out-degree hubs are split into 512-edge WorkChunks for load balance under dynamic scheduling.
//   - Narrow frontiers (fsize < 32 && frontier_edges < 2048) execute on one thread without OpenMP
//     barriers to eliminate fork/sync overhead on deep sequential chains (e.g., adversarial paths).
#include "mis.hpp"
#include "frontier.hpp"

#include <algorithm>
#include <cstdint>
#include <omp.h>
#include <vector>

namespace {

enum : uint8_t { UNKNOWN = 0, IN_MIS = 1, OUT_MIS = 2 };

struct WorkChunk {
    uint32_t u;
    uint64_t begin;
    uint64_t end;
};

constexpr uint64_t kEdgeChunkSize = 512;

inline uint32_t next_pow2_u32(uint32_t x) {
    uint32_t p = 1;
    while (p < x) p <<= 1;
    return p;
}

inline uint64_t push_vertex_chunks(uint32_t v, const std::vector<uint64_t>& out_ptr,
                                   std::vector<WorkChunk>& buf) {
    uint64_t beg = out_ptr[v], end = out_ptr[v + 1];
    if (beg == end) return 0;
    uint64_t deg = end - beg;
    if (deg <= kEdgeChunkSize) {
        buf.push_back({v, beg, end});
        return deg;
    }
    for (uint64_t pos = beg; pos < end; pos += kEdgeChunkSize) {
        buf.push_back({v, pos, std::min(pos + kEdgeChunkSize, end)});
    }
    return deg;
}

// Climb the padded heap-style TAS tree from leaf_idx toward root 1.
// Returns true iff this thread completed the last remaining blocker at root 1.
inline bool climb_tas_tree(uint8_t* tree, uint32_t leaf_idx, Counters& c) {
    uint32_t idx = leaf_idx;
    while (true) {
        ++c.ao;
        uint8_t prev = __atomic_exchange_n(&tree[idx], (uint8_t)1, __ATOMIC_SEQ_CST);
        if (prev != 0) return false;
        if (idx == 1) return true;
        if (__atomic_load_n(&tree[idx ^ 1], __ATOMIC_SEQ_CST) == 0) return false;
        idx >>= 1;
    }
}

inline void process_chunk(const WorkChunk& wc,
                          uint8_t* status,
                          const std::vector<uint32_t>& out_col,
                          const std::vector<uint32_t>& out_leaf,
                          const std::vector<uint64_t>& out_ptr,
                          const std::vector<uint64_t>& tas_base,
                          uint8_t* tas_trees,
                          std::vector<WorkChunk>& lb,
                          uint64_t& next_edges,
                          Counters& c) {
    uint32_t u = wc.u;
    bool u_in = (__atomic_load_n(&status[u], __ATOMIC_RELAXED) == IN_MIS);

    if (u_in) {
        for (uint64_t e = wc.begin; e < wc.end; ++e) {
            uint32_t w = out_col[e];
            ++c.ex;
            if (__atomic_load_n(&status[w], __ATOMIC_RELAXED) == OUT_MIS) continue;
            uint8_t expected = UNKNOWN;
            if (__atomic_compare_exchange_n(&status[w], &expected, OUT_MIS, false,
                                             __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                next_edges += push_vertex_chunks(w, out_ptr, lb);
            }
        }
    } else {
        for (uint64_t e = wc.begin; e < wc.end; ++e) {
            uint32_t w = out_col[e];
            ++c.ex;
            if (__atomic_load_n(&status[w], __ATOMIC_ACQUIRE) == OUT_MIS) continue;
            uint32_t leaf = out_leaf[e];
            bool wake = (leaf == 0) ? true : climb_tas_tree(tas_trees + tas_base[w], leaf, c);
            if (wake) {
                uint8_t expected = UNKNOWN;
                if (__atomic_compare_exchange_n(&status[w], &expected, IN_MIS, false,
                                                 __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                    next_edges += push_vertex_chunks(w, out_ptr, lb);
                }
            }
        }
    }
}

}  // namespace

MisResult mis_v3(const CSR& g, const std::vector<uint32_t>& pi, const Params& P, Stats& S) {
    S = Stats();
    uint32_t n = g.n;
    if (n == 0) return {};

    int T = P.threads > 0 ? P.threads : 1;
    double t0 = now_ms();

    // 1. Count blockers (in_deg) and dependents (out_deg) per vertex.
    std::vector<uint32_t> in_deg(n, 0), out_deg(n, 0);
#pragma omp parallel for num_threads(T) schedule(static) if (T > 1 && n >= 2048)
    for (long v = 0; v < (long)n; ++v) {
        uint32_t pv = pi[(uint32_t)v];
        uint32_t ind = 0, outd = 0;
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            if (pi[g.adj[e]] < pv) ++ind;
            else ++outd;
        }
        in_deg[v] = ind;
        out_deg[v] = outd;
    }

    // 2. Prefix sums for directed dependents CSR (out_ptr) and flat padded TAS-tree layout.
    std::vector<uint64_t> out_ptr(n + 1, 0);
    std::vector<uint64_t> tas_base(n, 0);
    std::vector<uint32_t> tas_L(n, 0);
    uint64_t total_tas_nodes = 0;

    for (uint32_t v = 0; v < n; ++v) {
        out_ptr[v + 1] = out_ptr[v] + out_deg[v];
        if (in_deg[v] >= 2) {
            uint32_t L = next_pow2_u32(in_deg[v]);
            tas_L[v] = L;
            tas_base[v] = total_tas_nodes;
            total_tas_nodes += (uint64_t)2 * L;
        }
    }

    uint64_t total_dir = out_ptr[n];
    std::vector<uint32_t> out_col(total_dir);
    std::vector<uint32_t> out_leaf(total_dir);
    std::vector<uint64_t> out_write_pos(out_ptr.begin(), out_ptr.begin() + n);
    std::vector<uint8_t> tas_trees(total_tas_nodes, 0);

    // 3. Build padded TAS trees (bottom-up internal init) and reverse-edge leaf index.
#pragma omp parallel for num_threads(T) schedule(dynamic, 256) if (T > 1 && n >= 2048)
    for (long vi = 0; vi < (long)n; ++vi) {
        uint32_t v = (uint32_t)vi;
        uint32_t k = in_deg[v];
        if (k == 0) continue;

        uint32_t L = tas_L[v];
        if (k >= 2) {
            uint8_t* tree = tas_trees.data() + tas_base[v];
            for (uint32_t i = k; i < L; ++i) tree[L + i] = 1;
            for (uint32_t i = L - 1; i >= 1; --i) {
                tree[i] = (uint8_t)(tree[2 * i] & tree[2 * i + 1]);
            }
        }

        uint32_t pv = pi[v];
        uint32_t local_rank = 0;
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            uint32_t u = g.adj[e];
            if (pi[u] < pv) {
                uint32_t leaf_pos = (k == 1) ? 0u : (L + local_rank++);
                uint64_t pos = __atomic_fetch_add(&out_write_pos[u], 1ULL, __ATOMIC_RELAXED);
                out_col[pos] = v;
                out_leaf[pos] = leaf_pos;
            }
        }
    }

    std::vector<uint8_t> status(n, UNKNOWN);

    S.init_ms = now_ms() - t0;
    S.extra_bytes = (uint64_t)(n + 1) * 8          // out_ptr
                  + total_dir * 4 * 2              // out_col + out_leaf
                  + (uint64_t)n * 8                // tas_base
                  + (uint64_t)n * 4 * 2            // in_deg + tas_L
                  + total_tas_nodes                // padded TAS-tree flags
                  + (uint64_t)n;                   // status

    double t1 = now_ms();

    // 4. Round 1: vertices with in_deg == 0 join the MIS immediately.
    std::vector<WorkChunk> cur, next;
    std::vector<std::vector<WorkChunk>> loc(T);
    uint64_t init_frontier_size = 0;
    uint64_t frontier_edges = 0;

    if (T == 1 || n < 2048) {
        for (uint32_t v = 0; v < n; ++v) {
            if (in_deg[v] == 0) {
                status[v] = IN_MIS;
                ++init_frontier_size;
                frontier_edges += push_vertex_chunks(v, out_ptr, cur);
            }
        }
    } else {
#pragma omp parallel num_threads(T) reduction(+ : init_frontier_size, frontier_edges)
        {
            std::vector<WorkChunk>& lb = loc[omp_get_thread_num()];
#pragma omp for schedule(static)
            for (long v = 0; v < (long)n; ++v) {
                if (in_deg[v] == 0) {
                    status[v] = IN_MIS;
                    ++init_frontier_size;
                    frontier_edges += push_vertex_chunks((uint32_t)v, out_ptr, lb);
                }
            }
        }
        cur.reserve(init_frontier_size);
        for (auto& b : loc) {
            cur.insert(cur.end(), b.begin(), b.end());
            b.clear();
        }
    }

    S.rounds = 1;
    S.frontier.push_back((uint32_t)init_frontier_size);

    // 5. Phase-parallel wake-up propagation with adaptive sequential fast-path.
    Counters total_c;
    while (!cur.empty()) {
        if (now_ms() - t1 > P.max_seconds * 1000.0) {
            S.timed_out = true;
            break;
        }
        ++S.rounds;
        size_t fsize = cur.size();
        uint64_t next_edges = 0;

        if (T == 1 || (fsize < 32 && frontier_edges < 2048)) {
            next.clear();
            for (size_t i = 0; i < fsize; ++i) {
                process_chunk(cur[i], status.data(), out_col, out_leaf, out_ptr,
                              tas_base, tas_trees.data(), next, next_edges, total_c);
            }
            S.frontier.push_back((uint32_t)next.size());
        } else {
            uint64_t ex = 0, ao = 0;
#pragma omp parallel num_threads(T) reduction(+ : ex, ao, next_edges)
            {
                std::vector<WorkChunk>& lb = loc[omp_get_thread_num()];
                lb.clear();
                Counters lc;
#pragma omp for schedule(dynamic, 8)
                for (long i = 0; i < (long)fsize; ++i) {
                    process_chunk(cur[i], status.data(), out_col, out_leaf, out_ptr,
                                  tas_base, tas_trees.data(), lb, next_edges, lc);
                }
                ex += lc.ex;
                ao += lc.ao;
            }
            total_c.ex += ex;
            total_c.ao += ao;
            next.clear();
            for (auto& b : loc) {
                next.insert(next.end(), b.begin(), b.end());
                b.clear();
            }
            S.frontier.push_back((uint32_t)next.size());
        }

        cur.swap(next);
        frontier_edges = next_edges;
    }

    S.edge_exams = total_c.ex;
    S.atomic_ops = total_c.ao;

    // 6. Materialize 0/1 MIS membership vector.
    MisResult in(n, 0);
#pragma omp parallel for num_threads(T) schedule(static) if (T > 1 && n >= 2048)
    for (long v = 0; v < (long)n; ++v) {
        in[v] = (status[v] == IN_MIS) ? 1 : 0;
    }

    S.core_ms = now_ms() - t1;
    return in;
}
