#pragma once
// stats.hpp: counters shared by every variant, the harness and the tests (Params, Stats, Counters, timer).
#include <chrono>
#include <cstdint>
#include <vector>

struct Params {
    int threads = 1;
    double max_seconds = 1e30;   // a variant stops early (timed_out) past this budget
};

struct Stats {
    double init_ms = 0, core_ms = 0;
    uint64_t rounds = 0;         // measured dependence depth (frontier rounds)
    uint64_t edge_exams = 0;     // adjacency entries read (all phases)
    uint64_t atomic_ops = 0;     // atomic read-modify-writes (counter decrements / TAS steps)
    uint64_t extra_bytes = 0;    // auxiliary memory beyond the CSR and the output
    bool timed_out = false;
    bool is_stub = false;        // set by the placeholder bodies of v2/v3/v4 until a member implements them
    std::vector<uint32_t> frontier;  // frontier size per round (parallelism profile)
};

// Per-thread counters, summed into Stats at the end of a parallel region (no sharing, no atomics).
struct Counters { uint64_t ex = 0, ao = 0; };

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
