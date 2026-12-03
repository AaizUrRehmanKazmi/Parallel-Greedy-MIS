#include "checker.hpp"

bool check_valid(const CSR& g, const MisResult& s, std::string* why) {
    if (s.size() != g.n) { if (why) *why = "wrong output size"; return false; }
    for (uint32_t v = 0; v < g.n; ++v) {
        bool has_in = false;
        for (uint64_t e = g.off[v]; e < g.off[v + 1]; ++e) {
            if (s[g.adj[e]]) {
                has_in = true;
                if (s[v]) { if (why) *why = "not independent at vertex " + std::to_string(v); return false; }
            }
        }
        if (!s[v] && !has_in) { if (why) *why = "not maximal at vertex " + std::to_string(v); return false; }
    }
    return true;
}

bool check_equal(const MisResult& out, const MisResult& ref, std::string* why) {
    if (out.size() != ref.size()) { if (why) *why = "size differs"; return false; }
    for (size_t v = 0; v < ref.size(); ++v)
        if (out[v] != ref[v]) {
            if (why) *why = "first difference at vertex " + std::to_string(v);
            return false;
        }
    return true;
}
