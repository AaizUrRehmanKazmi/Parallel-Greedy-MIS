#pragma once
#include <string>
#include "graph.hpp"
#include "mis.hpp"

// Independence + maximality, independent of v1 (proposal 5.1, level 1).
bool check_valid(const CSR& g, const MisResult& s, std::string* why = nullptr);

// Exact equality with the sequential result for the same priorities (proposal 5.1, level 2).
// Reports the first vertex where the two sets differ.
bool check_equal(const MisResult& out, const MisResult& ref, std::string* why = nullptr);
