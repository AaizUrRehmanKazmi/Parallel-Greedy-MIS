#pragma once
// Common interface for every variant. out[v] == 1 iff v is in the MIS.
// pi[v] = rank in the greedy order (smaller = earlier). All variants must return the same set as v1 (sequential).
#include <vector>
#include "stats.hpp"
#include "graph.hpp"

typedef std::vector<uint8_t> MisResult;
typedef MisResult (*MisFn)(const CSR&, const std::vector<uint32_t>&, const Params&, Stats&);

// Naming follows the repository design (src/v1_seq.cpp, src/v2_naive.cpp, src/v3_tas.cpp,
// src/v4_atomic.cpp, src/vhybrid.cpp).
MisResult mis_v1(const CSR&, const std::vector<uint32_t>&, const Params&, Stats&);  // sequential greedy   (proposal V0)
MisResult mis_v2(const CSR&, const std::vector<uint32_t>&, const Params&, Stats&);  // naive round rescan   (proposal V1)
MisResult mis_v3(const CSR&, const std::vector<uint32_t>&, const Params&, Stats&);  // TAS-tree wake-up       (proposal V3)
MisResult mis_v4(const CSR&, const std::vector<uint32_t>&, const Params&, Stats&);  // atomic-counter wake-up (proposal V2)
MisResult mis_vhybrid(const CSR&, const std::vector<uint32_t>&, const Params&, Stats&);  // best-of V2/V3 + AVX2 + adaptive hybrid (proposal V4)

struct Variant { const char* name; MisFn fn; bool parallel; };
inline const std::vector<Variant>& variants() {
    static const std::vector<Variant> v = {
        {"v1", mis_v1, false}, {"v2", mis_v2, true}, {"v3", mis_v3, true}, {"v4", mis_v4, true},
        {"vhybrid", mis_vhybrid, true}};
    return v;
}
