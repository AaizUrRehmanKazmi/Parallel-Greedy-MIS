// Priority permutations: pi[v] = position of v in the greedy order (smaller = earlier = higher priority).
#include <algorithm>
#include <numeric>
#include <random>
#include <stdexcept>
#include "graph.hpp"

using namespace std;

vector<uint32_t> make_priorities(const CSR& g, const string& order, uint64_t seed) {
    uint32_t n = g.n;
    vector<uint32_t> perm(n), pi(n);
    iota(perm.begin(), perm.end(), 0u);
    mt19937_64 r(seed ^ 0x9e3779b97f4a7c15ULL);
    if (order == "identity") {
        // pi[v] = v: adversarial for paths (dependence depth n)
    } else if (order == "random") {
        shuffle(perm.begin(), perm.end(), r);
    } else if (order == "degdesc") {
        shuffle(perm.begin(), perm.end(), r);  // random tie-break
        stable_sort(perm.begin(), perm.end(), [&](uint32_t a, uint32_t b) { return g.deg(a) > g.deg(b); });
    } else {
        throw runtime_error("unknown order: " + order);
    }
    for (uint32_t i = 0; i < n; ++i) pi[perm[i]] = i;
    return pi;
}
