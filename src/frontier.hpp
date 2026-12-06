#pragma once
// Shared frontier engine (proposal 4.3), used as-is by v3/v4: one persistent parallel region,
// dynamic scheduling over the current frontier, per-thread buffers for newly ready vertices,
// compaction after the barrier. C4 (adaptive hybrid: small frontier -> one thread, no barrier) and
// C2 (split hub neighbour lists) are NOT implemented here -- adding them here would change v3/v4's
// own measurements, which are meant to isolate the wake-up-rule comparison. Both are implemented
// instead in vhybrid.cpp's own loop, alongside AVX2 init and the per-vertex TAS/counter choice
// (see report/04_implementation_v3_v4.md, Section 4.5).
// TODO: parallel prefix-sum compaction instead of omp single (not pursued -- see proposal H3).
#include <omp.h>
#include <vector>
#include "stats.hpp"

// process(v, local_buffer, counters): decide v, notify later neighbours, push newly ready vertices.
template <class F>
void frontier_loop(int T, std::vector<uint32_t>& cur, F&& process, Stats& S, const Params& P, double t0) {
    std::vector<std::vector<uint32_t>> loc(T);
    uint64_t ex = 0, ao = 0;
#pragma omp parallel num_threads(T) reduction(+ : ex, ao)
    {
        std::vector<uint32_t>& lb = loc[omp_get_thread_num()];
        Counters c;
        while (!cur.empty()) {
#pragma omp for schedule(dynamic, 64)
            for (long i = 0; i < (long)cur.size(); ++i) process(cur[i], lb, c);
            // implicit barrier above; the single below rebuilds cur, implicit barrier after it
#pragma omp single
            {
                S.frontier.push_back((uint32_t)cur.size());
                cur.clear();
                for (auto& b : loc) { cur.insert(cur.end(), b.begin(), b.end()); b.clear(); }
                S.rounds++;
                if (now_ms() - t0 > P.max_seconds * 1000.0) { S.timed_out = true; cur.clear(); }
            }
        }
        ex += c.ex;
        ao += c.ao;
    }
    S.edge_exams += ex;
    S.atomic_ops += ao;
}

// Atomic helpers on plain arrays (1-byte / 4-byte), so state arrays stay compact.
inline uint8_t ld_relaxed(const uint8_t* p) { return __atomic_load_n(p, __ATOMIC_RELAXED); }
inline void st_relaxed(uint8_t* p, uint8_t v) { __atomic_store_n(p, v, __ATOMIC_RELAXED); }
