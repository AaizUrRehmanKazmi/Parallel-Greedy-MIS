#pragma once

#include "mis_interface.hpp"

// V3: Phase-Parallel Greedy MIS with Padded TAS-Tree Wake-Up (Member 2).
// Based on Shen, Wan, Gu, Sun (SPAA 2022), Section 5.3.
//
// Features:
//  - Reverse-edge index mapping each blocker (u -> v) to its unique leaf in v's TAS tree
//  - Padded heap-style binary TAS trees (padding leaves = 1, bottom-up internal init)
//  - Atomic status guard ensuring each vertex transitions and notifies at most once
//  - OpenMP explicit chunked worklist adapting the binary-forking wake-up model
namespace mis {

// Runs V3 TAS-Tree Wake-Up on `g` with priority array `prio` and `num_threads` OpenMP threads.
// Populates `stats` (rounds, edge_exams, setup_ms, solve_ms) and returns a 0/1 MIS mask.
std::vector<uint8_t> mis_v3_tas_tree(
    const CSRGraph& g,
    const std::vector<uint32_t>& prio,
    int num_threads,
    Stats& stats);

}  // namespace mis
