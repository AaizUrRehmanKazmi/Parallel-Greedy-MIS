#pragma once
// Shared types used by every variant, the harness and the tests.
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
    std::vector<uint32_t> frontier;  // frontier size per round (parallelism profile)
};

inline double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}
