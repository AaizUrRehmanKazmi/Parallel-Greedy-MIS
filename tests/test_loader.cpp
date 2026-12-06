// Loader tests: SNAP-style text parsing, sparse ids, duplicates, self loops, CRLF, binary cache roundtrip.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include "graph.hpp"

using namespace std;
static int failures = 0;
#define CHECK(c, msg) do { if (!(c)) { printf("FAIL: %s\n", msg); ++failures; } } while (0)

static void write(const string& p, const string& s) { ofstream f(p, ios::binary); f << s; }

static string temp_dir() {
#ifdef _WIN32
    if (const char* t = getenv("TEMP")) return string(t);
    if (const char* t = getenv("TMP")) return string(t);
    return ".";
#else
    return "/tmp";
#endif
}

int main() {
    string td = temp_dir();
    string tmp = td + "/mis_loader_test.txt";
    string tmp_csr = td + "/mis_loader_test.csr";
    string tmp_empty_csr = td + "/mis_loader_test_empty.csr";
    {   // SNAP header, tab separated, directed duplicates (both directions), a self loop, a repeated edge
        write(tmp, "# Directed graph\n# FromNodeId\tToNodeId\n0\t11\n11\t0\n5\t5\n5\t11\n5\t11\n7\t5\n");
        CSR g = load_edge_list(tmp);
        string why;
        CHECK(validate_csr(g, &why), ("validate: " + why).c_str());
        CHECK(g.n == 4, "compact: ids {0,5,7,11} -> n == 4");
        CHECK(g.m() == 3, "edges {0-11, 5-11, 5-7} after dedupe/self-loop removal");
        CSR h = load_edge_list(tmp, false);
        CHECK(h.n == 12, "no-compact keeps max id + 1");
    }
    {   // CRLF, space separator, extra weight column, comment with '%'
        write(tmp, "% comment\r\n1 2 0.5\r\n2 3 0.7\r\n\r\n3 1 9\r\n");
        CSR g = load_edge_list(tmp);
        CHECK(g.n == 3 && g.m() == 3, "triangle parsed from CRLF + weights");
        CHECK(validate_csr(g), "triangle valid");
    }
    {   // empty and comment-only files
        write(tmp, "");
        CHECK(load_edge_list(tmp).n == 0, "empty file -> n == 0");
        write(tmp, "# nothing here\n");
        CHECK(load_edge_list(tmp).n == 0, "comment-only file -> n == 0");
    }
    {   // binary cache roundtrip on a generated graph
        CSR g = gen_rmat(12, 16, 7);
        CHECK(validate_csr(g), "rmat valid");
        CHECK(save_csr(g, tmp_csr), "save_csr");
        CSR h = load_csr(tmp_csr);
        CHECK(h.n == g.n && h.off == g.off && h.adj == g.adj, "cache roundtrip identical");
        CSR e;  // n == 0
        e.off.assign(1, 0);
        CHECK(save_csr(e, tmp_empty_csr), "save empty");
        CHECK(load_csr(tmp_empty_csr).n == 0, "load empty");
    }
    {   // corrupt cache is rejected
        write(tmp, "this is not a cache file at all");
        bool threw = false;
        try { load_csr(tmp); } catch (...) { threw = true; }
        CHECK(threw, "bad magic rejected");
        bool threw2 = false;
        try { load_edge_list("/nonexistent/file.txt"); } catch (...) { threw2 = true; }
        CHECK(threw2, "missing file throws");
    }
    for (const char* spec : {"er:2000:8", "rmat:10:8", "grid:20:30", "path:100", "ring:100"}) {
        string why;
        CHECK(validate_csr(make_graph(spec, 3), &why), spec);
    }
    printf("loader tests: %d failures\n", failures);
    return failures ? 1 : 0;
}
