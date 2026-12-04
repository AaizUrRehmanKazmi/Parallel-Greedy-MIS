# Parallel Greedy MIS — V3 (TAS-Tree Wake-Up)

**Member 2 Deliverable (Team Deadlock — CS3006 Parallel and Distributed Computing, Section D)**  
Implements **V3 (Phase-Parallel TAS-Tree Wake-Up)** based on Shen, Wan, Gu, and Sun (SPAA 2022, Section 5.3), along with standalone verification, stress tests, Day 1 design doc, report sections, and slide notes.

---

## Directory Structure

```text
v3/
├── include/
│   ├── mis_interface.hpp   # Shared team CSRGraph, Stats, and V3 signature
│   └── v3_tas_tree.hpp     # Public V3 declaration
├── src/
│   ├── v3_tas_tree.cpp     # V3 TAS-Tree Wake-Up implementation (OpenMP)
│   ├── v1_and_checker.hpp  # Local V1 sequential baseline, checker, graph generators
│   └── test_v3.cpp         # Multi-thread correctness suite + CSV mini-benchmark
└── docs/
    ├── v3_design.md        # Day 1 design doc & 14-vertex worked trace
    ├── report_member2.md   # Report Sections 2, 3 (V3), 6 (Discussion), References
    └── slides_member2.md   # Member 2 slide outline & speaker notes
```

---

## Build and Run Instructions

### Prerequisites
- `g++` with C++17 and OpenMP support (verified with MSYS2 UCRT64 `g++ 14.2.0` on Windows)

### Compile (Exact Team Flags)
```bash
g++ -O3 -fopenmp -march=native -std=c++17 -Wall -Wextra -Werror \
    -Iinclude src/v3_tas_tree.cpp src/test_v3.cpp -o test_v3
```

*(On Windows PowerShell, output executable is `test_v3.exe`.)*

### Run Correctness & Multi-Thread Stress Suite (1, 2, 4, 8 threads)
```bash
./test_v3
```
Tests `empty_graph`, `worked_14_vertex`, `single_vertex`, `edgeless_1000`, `complete_200`, `star_hub_first_4k`, `tas_star_4095_concurrent` (4,095 concurrent tree climbers), non-power-of-two TAS padding boundaries (`k = 3, 5, 6, 7, 9, 17, 33`), `path_random_5k`, `path_adversarial_400`, `grid_64x64`, `erdos_renyi_sparse_10k`, `erdos_renyi_dense_1k`, and `rmat_16k` against sequential V1 using independence, maximality, and exact-match checks.

### Run Local V3 CSV Mini-Benchmark (1 warm-up + 10 timed runs + median)
```bash
./test_v3 --bench
```
Outputs CSV rows matching the team schema:
`version,graph,n,m,threads,run,time_ms,rounds,edge_exams,mis_size,correct`

---

## Integrating V3 into the Shared Team Repository

1. Copy `include/v3_tas_tree.hpp` and `src/v3_tas_tree.cpp` into your team repository.
2. Adjust `#include "mis_interface.hpp"` (or map `CSRGraph` / `Stats` fields if Member 1 named the struct fields slightly differently—`n`, `m`, `row_ptr`, `col_idx`, `rounds`, `edge_exams`).
3. Compile alongside `main.cpp`, `v1.cpp`, `v2.cpp`, `v4.cpp` with `g++ -O3 -fopenmp -march=native -std=c++17`.
4. **Race detection note (Windows vs. Linux):** Native Windows MinGW/MSYS2 `g++` does not ship `libtsan` (`-fsanitize=thread` fails at link time). Run Member 1's `-fsanitize=thread` race-detection suite on Linux / WSL before locking Day 3's verification gate.
