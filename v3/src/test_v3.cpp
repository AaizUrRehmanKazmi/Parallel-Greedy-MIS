#include "v1_and_checker.hpp"
#include "v3_tas_tree.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

using namespace mis;
using namespace mis::test;

struct TestCase {
    std::string name;
    CSRGraph g;
    std::vector<uint32_t> prio;
    int repeat_stress;
};

bool verify_case(const TestCase& tc, const std::vector<int>& thread_counts) {
    const auto v1 = mis_v1_sequential(tc.g, tc.prio);
    const char* reason = nullptr;

    for (int threads : thread_counts) {
        for (int iter = 0; iter < tc.repeat_stress; ++iter) {
            Stats st;
            const auto v3 = mis_v3_tas_tree(tc.g, tc.prio, threads, st);
            if (!check_mis(tc.g, v3, v1, reason)) {
                std::cerr << "[FAIL] " << tc.name
                          << " (n=" << tc.g.n << ", m=" << tc.g.m
                          << ", threads=" << threads << ", iter=" << iter
                          << "): " << reason << "\n";
                return false;
            }
        }
    }

    Stats st;
    (void)mis_v3_tas_tree(tc.g, tc.prio, thread_counts.back(), st);
    const uint64_t mis_size = std::accumulate(v1.begin(), v1.end(), uint64_t{0});
    std::cout << "[PASS] " << std::left << std::setw(28) << tc.name
              << " n=" << std::setw(7) << tc.g.n
              << " m=" << std::setw(8) << tc.g.m
              << " mis=" << std::setw(7) << mis_size
              << " rounds=" << std::setw(6) << st.rounds
              << " exams=" << st.edge_exams << "\n";
    return true;
}

bool verify_worked_14_vertex() {
    const std::vector<std::pair<uint32_t, uint32_t>> edges = {
        {0, 3}, {0, 4}, {0, 7},
        {1, 4}, {1, 5},
        {2, 5}, {2, 6},
        {3, 7}, {3, 8},
        {4, 7}, {4, 9}, {4, 10},
        {5, 9}, {5, 11},
        {6, 11}, {6, 12},
        {7, 10}, {7, 13},
        {8, 13},
        {9, 12}, {9, 13},
        {10, 13},
        {11, 12}
    };
    const CSRGraph g = build_csr_from_edges(14, edges);
    std::vector<uint32_t> prio(14);
    std::iota(prio.begin(), prio.end(), 0);
    const std::vector<uint8_t> expected = {1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0};

    for (int t : {1, 2, 4, 8}) {
        Stats st;
        const auto v3 = mis_v3_tas_tree(g, prio, t, st);
        if (v3 != expected) {
            std::cerr << "[FAIL] worked_14_vertex at threads=" << t << "\n";
            return false;
        }
    }
    std::cout << "[PASS] worked_14_vertex             n=14      m=23       mis=7       (matches hand trace)\n";
    return true;
}

void run_csv_benchmark(const std::vector<int>& thread_counts) {
    std::cout << "\nversion,graph,n,m,threads,run,time_ms,rounds,edge_exams,mis_size,correct\n";
    struct BenchGraph {
        std::string name;
        CSRGraph g;
        std::vector<uint32_t> prio;
    };
    std::vector<BenchGraph> suite;
    {
        auto g = gen_erdos_renyi(50000, 400000, 42);
        suite.push_back({"erdos_renyi_50k", std::move(g), make_random_priorities(50000, 101)});
    }
    {
        auto g = gen_rmat_like(15, 300000, 77);
        suite.push_back({"rmat_32k", std::move(g), make_random_priorities(1u << 15, 202)});
    }
    {
        auto g = gen_grid(200, 200);
        suite.push_back({"grid_200x200", std::move(g), make_random_priorities(40000, 303)});
    }
    {
        auto g = gen_path(20000);
        suite.push_back({"path_random_20k", std::move(g), make_random_priorities(20000, 404)});
    }
    {
        auto g = gen_path(2000);
        std::vector<uint32_t> adv(2000);
        std::iota(adv.begin(), adv.end(), 0);
        suite.push_back({"path_adv_2k", std::move(g), std::move(adv)});
    }

    for (const auto& bg : suite) {
        const auto v1 = mis_v1_sequential(bg.g, bg.prio);
        const char* reason = nullptr;
        for (int t : thread_counts) {
            // 1 warm-up run
            Stats warmup_st;
            (void)mis_v3_tas_tree(bg.g, bg.prio, t, warmup_st);

            std::vector<double> times;
            times.reserve(10);
            Stats last_st;
            bool all_ok = true;
            uint64_t mis_size = 0;

            for (int r = 1; r <= 10; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                const auto v3 = mis_v3_tas_tree(bg.g, bg.prio, t, last_st);
                const auto t1 = std::chrono::steady_clock::now();
                const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                times.push_back(ms);
                const bool ok = check_mis(bg.g, v3, v1, reason);
                all_ok = all_ok && ok;
                mis_size = std::accumulate(v3.begin(), v3.end(), uint64_t{0});
                std::cout << "V3," << bg.name << "," << bg.g.n << "," << bg.g.m << ","
                          << t << "," << r << "," << std::fixed << std::setprecision(3) << ms << ","
                          << last_st.rounds << "," << last_st.edge_exams << ","
                          << mis_size << "," << (ok ? 1 : 0) << "\n";
            }
            std::sort(times.begin(), times.end());
            const double median = 0.5 * (times[4] + times[5]);
            std::cout << "V3," << bg.name << "," << bg.g.n << "," << bg.g.m << ","
                      << t << ",median," << std::fixed << std::setprecision(3) << median << ","
                      << last_st.rounds << "," << last_st.edge_exams << ","
                      << mis_size << "," << (all_ok ? 1 : 0) << "\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") {
            run_bench = true;
        }
    }

    const std::vector<int> threads = {1, 2, 4, 8};

    // Empty graph edge case
    {
        CSRGraph empty_g;
        Stats st;
        const auto res = mis_v3_tas_tree(empty_g, {}, 4, st);
        if (!res.empty() || st.rounds != 0 || st.edge_exams != 0) {
            std::cerr << "[FAIL] empty graph\n";
            return 1;
        }
        std::cout << "[PASS] empty_graph                  n=0       m=0\n";
    }

    if (!verify_worked_14_vertex()) return 1;

    std::vector<TestCase> cases;
    cases.push_back({"single_vertex", build_csr_from_edges(1, {}), {0}, 5});
    cases.push_back({"edgeless_1000", build_csr_from_edges(1000, {}), make_random_priorities(1000, 11), 5});
    cases.push_back({"complete_200", gen_complete(200), make_random_priorities(200, 12), 10});

    // Star hub highest priority (tests IN_MIS chunked hub exclusion)
    {
        std::vector<uint32_t> p(4096);
        std::iota(p.begin(), p.end(), 0);
        cases.push_back({"star_hub_first_4k", gen_star(4096), std::move(p), 5});
    }
    // Two-layer star: k leaves (k+1..2k) become IN_MIS, excluding 1..k, which then all
    // climb hub 0's padded TAS tree concurrently to put 0 into IN_MIS!
    auto make_two_layer_star = [](uint32_t k, const std::string& label, int repeats) {
        std::vector<std::pair<uint32_t, uint32_t>> edges;
        edges.reserve(2 * k);
        for (uint32_t i = 1; i <= k; ++i) {
            edges.emplace_back(0, i);
            edges.emplace_back(i, k + i);
        }
        std::vector<uint32_t> p(2 * k + 1);
        for (uint32_t i = 1; i <= k; ++i) {
            p[k + i] = i - 1;      // highest priority -> IN_MIS
            p[i] = k + i - 1;      // middle priority -> EXCLUDED
        }
        p[0] = 2 * k;              // lowest priority -> must climb TAS tree to become IN_MIS!
        return TestCase{label, build_csr_from_edges(2 * k + 1, edges), std::move(p), repeats};
    };
    cases.push_back(make_two_layer_star(4095, "tas_star_4095_concurrent", 5));
    // Non-power-of-two TAS padding boundary tests (k=3,5,6,7,9,17,33)
    for (uint32_t k : {3u, 5u, 6u, 7u, 9u, 17u, 33u}) {
        cases.push_back(make_two_layer_star(k, "tas_pad_k" + std::to_string(k), 30));
    }

    cases.push_back({"path_random_5k", gen_path(5000), make_random_priorities(5000, 21), 5});
    {
        std::vector<uint32_t> adv(400);
        std::iota(adv.begin(), adv.end(), 0);
        cases.push_back({"path_adversarial_400", gen_path(400), std::move(adv), 3});
    }
    cases.push_back({"grid_64x64", gen_grid(64, 64), make_random_priorities(4096, 31), 10});
    cases.push_back({"erdos_renyi_sparse_10k", gen_erdos_renyi(10000, 40000, 41), make_random_priorities(10000, 42), 10});
    cases.push_back({"erdos_renyi_dense_1k", gen_erdos_renyi(1000, 100000, 51), make_random_priorities(1000, 52), 10});
    cases.push_back({"rmat_16k", gen_rmat_like(14, 150000, 61), make_random_priorities(1u << 14, 62), 10});

    for (const auto& tc : cases) {
        if (!verify_case(tc, threads)) {
            return 1;
        }
    }

    std::cout << "\nAll correctness & multi-thread stress tests PASSED across 1, 2, 4, 8 threads.\n";

    if (run_bench) {
        run_csv_benchmark(threads);
    }
    return 0;
}
