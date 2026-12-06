// vhybrid.cpp -- STATUS: implemented
// Proposal name: "V4, our extension" (Section 4.1: "Best of V2/V3 plus AVX2 initialization, adaptive
// hybrid schedule and tuned chunking"). Not a new wake-up rule -- it takes the faster of v3's TAS-tree
// and v4's atomic-counter wake-up PER VERTEX, and adds the three optimizations the proposal's section 4.3
// and 4.4 (C3, C4, H3) committed to and frontier.hpp's own TODOs ("C4: adaptive hybrid", "C2: split hub
// neighbour lists") left undone:
//
//   1. AVX2 initialization (C3, H3): the earlier/later-degree count for each vertex is the one truly
//      data-parallel, branch-light loop in setup (compare 8 neighbours' pi[] against pi[v] at once via
//      _mm256_i32gather_epi32 + _mm256_cmpgt_epi32 + popcount), so it is the part of the paper's method
//      that actually vectorizes; the rest (pointer-chasing adjacency walks, atomic wake-ups) does not,
//      which is the honest answer to H3 ("the end-to-end gain is smaller because traversal is
//      memory-bound") -- we report both the init-phase speedup and the end-to-end one separately.
//   2. Per-vertex hybrid wake-up (the actual "best of V2/V3"): a vertex w with in_deg[w] >= HUB_THRESHOLD
//      gets v3's padded TAS tree (spreads a hub's contention over O(log k) nodes); a vertex below the
//      threshold gets v4's flat counter (cheaper per edge, no tree to build, wins when there is no real
//      contention to spread). HUB_THRESHOLD is the one tuned knob mentioned in proposal 4.3.4.
//   3. Adaptive hybrid schedule (C4): a round whose frontier is smaller than SERIAL_THRESHOLD is run on
//      the submitting thread with no `#pragma omp parallel` at all, skipping fork/join and barrier cost
//      entirely for the many small rounds a typical run has (the paper's own DG-depth analysis says most
//      rounds are small even when a few are large).
//   4. Hub neighbour-list splitting / tuned chunking (C2): when a round DOES go parallel, any vertex whose
//      dependent list is longer than EDGE_CHUNK is split into several independent (vertex, begin, end)
//      work items before scheduling, so one hub's huge notify-list is load-balanced across many threads
//      in that round instead of pinned to whichever single thread drew it from `schedule(dynamic, ...)`.
//
// Everything else (directed dependents CSR, reverse-edge index for tree leaves, the "an IN blocker
// excludes its dependents directly, an OUT blocker only notifies the wake-up structure" rule, round 1 =
// in-degree-0 vertices) is exactly v3's/v4's algorithm -- see those files for why that rule is needed for
// `rounds` to stay close to v2's instead of degenerating to "wait for the slowest blocker".
#include "mis.hpp"
#include <atomic>
#include <immintrin.h>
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
constexpr uint32_t HUB_THRESHOLD = 64;     // in-degree at/above which a vertex gets a TAS tree, not a counter
constexpr uint64_t SERIAL_THRESHOLD = 2048; // frontier size below which a round skips the parallel region
constexpr uint64_t EDGE_CHUNK = 256;        // a dependent list longer than this is split into sub-chunks

struct WorkItem { uint32_t v; uint64_t begin, end; };

// AVX2: counts, for 8 neighbours at a time, how many have pi[u] < pv (earlier) via a gather + compare +
// popcount of the comparison mask; the scalar tail (< 8 leftover neighbours) finishes the row.
inline void count_deg_avx2(const uint32_t* adj, uint64_t len, const uint32_t* pi, uint32_t pv,
                            uint32_t& ind, uint32_t& outd) {
    uint64_t e = 0;
    __m256i pv_vec = _mm256_set1_epi32((int32_t)pv);
    uint32_t ind_acc = 0;
    for (; e + 8 <= len; e += 8) {
        __m256i idx = _mm256_loadu_si256((const __m256i*)(adj + e));
        __m256i pu = _mm256_i32gather_epi32((const int*)pi, idx, 4);
        __m256i lt = _mm256_cmpgt_epi32(pv_vec, pu);  // pu < pv  <=>  pv > pu
        int mask = _mm256_movemask_ps(_mm256_castsi256_ps(lt));
        ind_acc += (uint32_t)__builtin_popcount((unsigned)mask);
    }
    ind += ind_acc;
    outd += (uint32_t)(e - 0) - ind_acc;  // the 8-wide block's later count = block size - earlier count
    for (; e < len; ++e) { if (pi[adj[e]] < pv) ++ind; else ++outd; }
}
}  // namespace

MisResult mis_vhybrid(const CSR& g, const std::vector<uint32_t>& pi, const Params& P, Stats& S) {
    S = Stats();
    uint32_t n = g.n;
    if (n == 0) return {};

    int T = P.threads > 0 ? P.threads : 1;
    double t0 = now_ms();

    // ---- 1. AVX2-vectorized in/out-degree count. ----
    std::vector<uint32_t> in_deg(n), out_deg(n);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) {
        uint32_t ind = 0, outd = 0;
        uint64_t len = g.off[v + 1] - g.off[v];
        count_deg_avx2(&g.adj[g.off[v]], len, pi.data(), pi[(uint32_t)v], ind, outd);
        in_deg[v] = ind;
        out_deg[v] = outd;
    }
    double t_avx = now_ms();

    // ---- Directed dependents CSR (out_ptr/out_col), blocked parallel prefix sum (same as v3/v4). ----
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

    // ---- 2. Per-vertex hybrid wake-up structure: TAS tree for hubs (in_deg >= HUB_THRESHOLD), a flat
    // ---- counter for everyone else. ----
    std::vector<uint64_t> tas_base(n, 0);
    std::vector<uint32_t> tas_L(n, 0);
    uint64_t total_tas_nodes = 0;
    for (uint32_t v = 0; v < n; ++v) {
        if (in_deg[v] >= HUB_THRESHOLD) {
            uint32_t L = next_pow2_u32(in_deg[v]);
            tas_L[v] = L;
            tas_base[v] = total_tas_nodes;
            total_tas_nodes += (uint64_t)2 * L;
        }
    }
    std::vector<uint32_t> cnt(in_deg);  // used only where tas_L[v] == 0 (non-hub)

    std::vector<uint32_t> out_col(total_dir), out_leaf(total_dir);
    std::unique_ptr<std::atomic<uint64_t>[]> write_pos(new std::atomic<uint64_t>[n]);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) write_pos[v].store(out_ptr[v], std::memory_order_relaxed);
    std::unique_ptr<std::atomic<uint8_t>[]> tas_trees;
    if (total_tas_nodes > 0) tas_trees.reset(new std::atomic<uint8_t>[total_tas_nodes]);

#pragma omp parallel for num_threads(T) schedule(dynamic, 256)
    for (long vi = 0; vi < (long)n; ++vi) {
        uint32_t v = (uint32_t)vi;
        uint32_t k = in_deg[v];
        if (k == 0) continue;
        bool is_hub = tas_L[v] > 0;
        uint32_t L = tas_L[v];
        std::atomic<uint8_t>* tree = is_hub ? tas_trees.get() + tas_base[v] : nullptr;
        if (is_hub) {
            for (uint32_t i = 0; i < k; ++i) tree[L + i].store(0, std::memory_order_relaxed);
            for (uint32_t i = k; i < L; ++i) tree[L + i].store(1, std::memory_order_relaxed);
            for (uint32_t i = L - 1; i >= 1; --i) {
                uint8_t l = tree[2 * i].load(std::memory_order_relaxed);
                uint8_t r = tree[2 * i + 1].load(std::memory_order_relaxed);
                tree[i].store((uint8_t)(l & r), std::memory_order_relaxed);
            }
        }
        uint32_t pv = pi[v];
        uint32_t local_rank = 0;
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            uint32_t u = g.adj[e];
            if (pi[u] < pv) {
                uint32_t leaf = is_hub ? (L + local_rank++) : 0;
                uint64_t pos = write_pos[u].fetch_add(1, std::memory_order_relaxed);
                out_col[pos] = v;
                out_leaf[pos] = leaf;
            }
        }
    }

    std::vector<uint8_t> status(n, UNKNOWN);
    S.init_ms = now_ms() - t0;
    S.extra_bytes = (uint64_t)(n + 1) * 8 + total_dir * 4 * 2 + (uint64_t)n * (4 + 8 + 4) + total_tas_nodes;

    double t1 = now_ms();

    // ---- Round 1: every in-degree-0 vertex has no blockers, so it is always IN. ----
    std::vector<std::vector<WorkItem>> loc(T);
    uint64_t init_frontier_size = 0;
    auto push_work = [&](uint32_t v, std::vector<WorkItem>& lb) {
        uint64_t b = out_ptr[v], e = out_ptr[v + 1];
        if (b == e) return;
        if (e - b <= EDGE_CHUNK) { lb.push_back({v, b, e}); return; }
        for (uint64_t p = b; p < e; p += EDGE_CHUNK) lb.push_back({v, p, std::min(p + EDGE_CHUNK, e)});
    };
#pragma omp parallel num_threads(T) reduction(+ : init_frontier_size)
    {
        std::vector<WorkItem>& lb = loc[omp_get_thread_num()];
#pragma omp for schedule(static)
        for (long v = 0; v < (long)n; ++v) {
            if (in_deg[v] == 0) {
                status[v] = IN_MIS;
                ++init_frontier_size;
                push_work((uint32_t)v, lb);
            }
        }
    }
    std::vector<WorkItem> cur;
    for (auto& b : loc) { cur.insert(cur.end(), b.begin(), b.end()); b.clear(); }
    S.rounds = 1;
    S.frontier.push_back((uint32_t)init_frontier_size);

    // ---- 3/4. Adaptive hybrid round loop: small frontiers run serially (no parallel region); large
    // ---- ones go parallel over the (already hub-chunked) work items. ----
    uint64_t total_ex = 0, total_ao = 0;
    bool timed_out = false;
    auto process_item = [&](const WorkItem& wi, std::vector<WorkItem>& lb, uint64_t& ex, uint64_t& ao) {
        bool v_in = status[wi.v] == IN_MIS;
        for (uint64_t e = wi.begin; e < wi.end; ++e) {
            uint32_t w = out_col[e];
            ++ex;
            if (v_in) {
                uint8_t expected = UNKNOWN;
                if (__atomic_compare_exchange_n(&status[w], &expected, OUT_MIS, false,
                                                 __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                    push_work(w, lb);
                }
            } else if (tas_L[w] > 0) {
                std::atomic<uint8_t>* tree = tas_trees.get() + tas_base[w];
                uint32_t idx = out_leaf[e];
                bool reached_root = false;
                while (true) {
                    ++ao;
                    uint8_t prev = tree[idx].exchange(1, std::memory_order_seq_cst);
                    if (prev != 0) break;
                    if (idx == 1) { reached_root = true; break; }
                    if (tree[idx ^ 1].load(std::memory_order_seq_cst) == 0) break;
                    idx >>= 1;
                }
                if (reached_root) {
                    uint8_t expected = UNKNOWN;
                    if (__atomic_compare_exchange_n(&status[w], &expected, IN_MIS, false,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                        push_work(w, lb);
                    }
                }
            } else {
                uint32_t old = __atomic_fetch_sub(&cnt[w], 1u, __ATOMIC_ACQ_REL);
                ++ao;
                if (old == 1) {
                    uint8_t expected = UNKNOWN;
                    if (__atomic_compare_exchange_n(&status[w], &expected, IN_MIS, false,
                                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
                        push_work(w, lb);
                    }
                }
            }
        }
    };

    while (!cur.empty()) {
        std::vector<WorkItem> next;
        if ((uint64_t)cur.size() < SERIAL_THRESHOLD || T == 1) {
            // Adaptive hybrid: skip the parallel region entirely for a small round.
            std::vector<WorkItem>& lb = loc[0];
            lb.clear();
            uint64_t ex = 0, ao = 0;
            for (auto& wi : cur) process_item(wi, lb, ex, ao);
            total_ex += ex; total_ao += ao;
            next.swap(lb);
        } else {
#pragma omp parallel num_threads(T) reduction(+ : total_ex, total_ao)
            {
                std::vector<WorkItem>& lb = loc[omp_get_thread_num()];
                uint64_t ex = 0, ao = 0;
#pragma omp for schedule(dynamic, 4)
                for (long i = 0; i < (long)cur.size(); ++i) process_item(cur[i], lb, ex, ao);
                total_ex += ex; total_ao += ao;
            }
            for (auto& b : loc) { next.insert(next.end(), b.begin(), b.end()); b.clear(); }
        }
        S.frontier.push_back((uint32_t)cur.size());
        S.rounds++;
        cur.swap(next);
        if (now_ms() - t1 > P.max_seconds * 1000.0) { timed_out = true; cur.clear(); }
    }
    S.edge_exams = total_ex;
    S.atomic_ops = total_ao;
    S.timed_out = timed_out;

    MisResult in(n, 0);
#pragma omp parallel for num_threads(T) schedule(static)
    for (long v = 0; v < (long)n; ++v) in[v] = (status[v] == IN_MIS) ? 1 : 0;

    S.core_ms = now_ms() - t1;
    (void)t_avx;
    return in;
}
