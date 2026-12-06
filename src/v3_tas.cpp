// v3_tas.cpp -- OWNER: M2 -- STATUS: implemented
// Proposal name: "V3, TAS-tree wake-up" (Shen, Wan, Gu, Sun, SPAA 2022, Section 5.3) -- the paper's own
// technique. A vertex w with k earlier neighbours gets a small complete binary tree of 1-byte test-and-set
// flags (heap-indexed, root = 1, leaves = [L, 2L-1] where L = next_pow2(k)); padding leaves k..L-1 start
// at 1 so an internal node whose subtree is entirely padding is pre-marked 1 too (bottom-up init). Each
// earlier neighbour u of w is assigned one leaf. When u is decided:
//   - if u is IN, w is excluded immediately via one compare_exchange on status[w] -- same shortcut as v4,
//     and for the same reason (waiting for the TREE to finish instead would wait for w's SLOWEST earlier
//     neighbour instead of its FIRST already-IN one).
//   - if u is OUT, u climbs w's tree from its own leaf: test-and-set the leaf, and keep climbing to the
//     parent only while the sibling subtree is already fully settled (its flag is 1); the thread that
//     reaches and claims the root is the one that knows ALL of w's earlier neighbours resolved OUT, and
//     wins a compare_exchange of status[w] to IN.
// This spreads the contention of an OUT vertex's many earlier-neighbour-resolution notifications over
// O(log k) tree nodes (at most 2 threads touch any one node) instead of v4's single shared counter per
// vertex (hypothesis H2: this should help on hub-heavy graphs like R-MAT and barely matter on uniform
// low-degree graphs, where v4 may even win by doing less work per edge).
//
// Building the tree needs a reverse-edge index: for directed edge u -> w (u earlier), u must know its
// assigned leaf inside w's tree. That assignment is naturally computed from w's own side (scanning w's
// adjacency row for earlier neighbours), so filling u's "dependents" CSR slot for this edge is a
// cross-vertex write -- each vertex w, while building its own tree, atomically claims the next free slot
// in EACH of its earlier neighbours' out_col/out_leaf arrays (one atomic fetch_add per earlier edge,
// amortised, not contended beyond the O(m) total count).
#include "mis.hpp"
#include "frontier.hpp"
#include <atomic>
#include <memory>
#include <omp.h>

namespace {
enum : uint8_t { UNKNOWN = 0, IN_MIS = 1, OUT_MIS = 2 };
inline uint32_t next_pow2_u32(uint32_t x) {
    if (x <= 1) return 1;
    uint32_t p = 1;
    while (p < x) p <<= 1;
    return p;
}
}  // namespace

MisResult mis_v3(const CSR& g, const std::vector<uint32_t>& pi, const Params& P, Stats& S) {
    S = Stats();
    uint32_t n = g.n;
    if (n == 0) return {};

    int T = P.threads > 0 ? P.threads : 1;
    double t0 = now_ms();

    // ---- Later-neighbour ("dependents") CSR sizes: in_deg/out_deg, same method as v4. ----
    std::vector<uint32_t> in_deg(n), out_deg(n);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) {
        uint32_t ind = 0, outd = 0;
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            if (pi[g.adj[e]] < pi[(uint32_t)v]) ++ind; else ++outd;
        }
        in_deg[v] = ind;
        out_deg[v] = outd;
    }
    std::vector<uint64_t> out_ptr(n + 1);
    std::vector<uint32_t> bstart(T + 1);
    for (int t = 0; t <= T; ++t) bstart[t] = (uint32_t)((uint64_t)n * t / T);
    std::vector<uint64_t> bsum(T, 0), bbase(T, 0);
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
        uint64_t s = 0;
        for (uint32_t v = bstart[t]; v < bstart[t + 1]; ++v) s += out_deg[v];
        bsum[t] = s;
    }
    for (int t = 1; t < T; ++t) bbase[t] = bbase[t - 1] + bsum[t - 1];
    uint64_t total_dir = T > 0 ? bbase[T - 1] + bsum[T - 1] : 0;
#pragma omp parallel for num_threads(T) schedule(static, 1)
    for (int t = 0; t < T; ++t) {
        uint64_t run = bbase[t];
        for (uint32_t v = bstart[t]; v < bstart[t + 1]; ++v) { out_ptr[v] = run; run += out_deg[v]; }
    }
    out_ptr[n] = total_dir;

    // ---- Per-vertex padded TAS-tree offsets (O(n) scan; cheap next to the O(m) work below). ----
    std::vector<uint64_t> tas_base(n, 0);
    std::vector<uint32_t> tas_L(n, 0);
    uint64_t total_tas_nodes = 0;
    for (uint32_t v = 0; v < n; ++v) {
        if (in_deg[v] > 0) {
            uint32_t L = next_pow2_u32(in_deg[v]);
            tas_L[v] = L;
            tas_base[v] = total_tas_nodes;
            total_tas_nodes += (uint64_t)2 * L;
        }
    }

    std::vector<uint32_t> out_col(total_dir), out_leaf(total_dir);
    std::unique_ptr<std::atomic<uint64_t>[]> write_pos(new std::atomic<uint64_t>[n]);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) write_pos[v].store(out_ptr[v], std::memory_order_relaxed);

    std::unique_ptr<std::atomic<uint8_t>[]> tas_trees;
    if (total_tas_nodes > 0) tas_trees.reset(new std::atomic<uint8_t>[total_tas_nodes]);

    // ---- Build each vertex's tree and hand each earlier neighbour its leaf (cross-vertex write). ----
#pragma omp parallel for num_threads(T) schedule(dynamic, 256)
    for (long vi = 0; vi < (long)n; ++vi) {
        uint32_t v = (uint32_t)vi;
        uint32_t k = in_deg[v];
        if (k == 0) continue;
        uint32_t L = tas_L[v];
        uint64_t base = tas_base[v];
        std::atomic<uint8_t>* tree = tas_trees.get() + base;
        for (uint32_t i = 0; i < k; ++i) tree[L + i].store(0, std::memory_order_relaxed);
        for (uint32_t i = k; i < L; ++i) tree[L + i].store(1, std::memory_order_relaxed);
        for (uint32_t i = L - 1; i >= 1; --i) {
            uint8_t l = tree[2 * i].load(std::memory_order_relaxed);
            uint8_t r = tree[2 * i + 1].load(std::memory_order_relaxed);
            tree[i].store((uint8_t)(l & r), std::memory_order_relaxed);
        }
        uint32_t pv = pi[v];
        uint32_t local_rank = 0;
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            uint32_t u = g.adj[e];
            if (pi[u] < pv) {
                uint32_t leaf = L + local_rank++;
                uint64_t pos = write_pos[u].fetch_add(1, std::memory_order_relaxed);
                out_col[pos] = v;
                out_leaf[pos] = leaf;
            }
        }
    }

    std::vector<uint8_t> status(n, UNKNOWN);
    S.init_ms = now_ms() - t0;
    S.extra_bytes = (uint64_t)(n + 1) * 8 + total_dir * 4 * 2 + (uint64_t)n * (8 + 4) + total_tas_nodes;

    double t1 = now_ms();

    // ---- Round 1: every in-degree-0 vertex has no blockers, so it is always IN. ----
    std::vector<std::vector<uint32_t>> loc(T);
    uint64_t init_frontier_size = 0;
#pragma omp parallel num_threads(T) reduction(+ : init_frontier_size)
    {
        std::vector<uint32_t>& lb = loc[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (long v = 0; v < (long)n; ++v) {
            if (in_deg[v] == 0) {
                status[v] = IN_MIS;
                ++init_frontier_size;
                if (out_deg[v] > 0) lb.push_back((uint32_t)v);
            }
        }
    }
    std::vector<uint32_t> cur;
    cur.reserve(init_frontier_size);
    for (auto& b : loc) { cur.insert(cur.end(), b.begin(), b.end()); b.clear(); }
    S.rounds = 1;
    S.frontier.push_back((uint32_t)init_frontier_size);

    // ---- Wake-up propagation: an IN vertex excludes its dependents directly; an OUT vertex climbs
    // ---- each dependent's TAS tree from its own assigned leaf. ----
    auto process = [&](uint32_t v, std::vector<uint32_t>& lb, Counters& c) {
        bool v_in = status[v] == IN_MIS;
        for (uint64_t e = out_ptr[v]; e < out_ptr[v + 1]; ++e) {
            uint32_t w = out_col[e];
            ++c.ex;
            if (v_in) {
                uint8_t expected = UNKNOWN;
                if (__atomic_compare_exchange_n(&status[w], &expected, OUT_MIS, false,
                                                 __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                    if (out_ptr[w + 1] > out_ptr[w]) lb.push_back(w);
                }
            } else {
                std::atomic<uint8_t>* tree = tas_trees.get() + tas_base[w];
                uint32_t idx = out_leaf[e];
                bool reached_root = false;
                while (true) {
                    ++c.ao;
                    uint8_t prev = tree[idx].exchange(1, std::memory_order_seq_cst);
                    if (prev != 0) break;  // lost the race at this node; the winner handles the parent
                    if (idx == 1) { reached_root = true; break; }
                    if (tree[idx ^ 1].load(std::memory_order_seq_cst) == 0) break;  // sibling not done yet
                    idx >>= 1;
                }
                if (reached_root) {
                    uint8_t expected = UNKNOWN;
                    if (__atomic_compare_exchange_n(&status[w], &expected, IN_MIS, false,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                        if (out_ptr[w + 1] > out_ptr[w]) lb.push_back(w);
                    }
                }
            }
        }
    };
    if (!cur.empty()) frontier_loop(T, cur, process, S, P, t1);

    MisResult in(n, 0);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) in[v] = (status[v] == IN_MIS) ? 1 : 0;

    S.core_ms = now_ms() - t1;
    return in;
}
