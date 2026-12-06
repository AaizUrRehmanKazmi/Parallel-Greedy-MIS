# Parallel Greedy Maximal Independent Set (MIS) with Phase-Parallel Wake-Up

**Course:** Parallel and Distributed Computing (CS3006), Section D  
**Team:** Team Deadlock (Aaiz Ur Rehman Kazmi, Aleena Imran, Hannan Abid)  
**Reference Paper:** Zheqi Shen, Zijin Wan, Yan Gu, and Yihan Sun, *"Many Sequential Iterative Algorithms Can Be Parallel and (Nearly) Work-efficient"*, ACM SPAA 2022 (Section 5.3, Algorithm 4, Fig. 4).

---

## 1. Repository Structure

```
.
├── src/
│   ├── mis.hpp           # Shared interface (CSR, Params, Stats, MisResult, variants())
│   ├── graph.hpp/.cpp    # Symmetric CSR builder, SNAP text loader, binary .csr cache
│   ├── gen.cpp           # Synthetic graph generators (ER, R-MAT, Grid, Path, Ring)
│   ├── prio.cpp          # Priority permutation generator (random, degdesc, identity)
│   ├── checker.hpp/.cpp  # Independence, maximality, and exact V1 match validators
│   ├── stats.hpp         # Timing, rounds, edge_exams, atomic_ops, extra_bytes, frontier
│   ├── frontier.hpp      # Shared OpenMP frontier engine + atomic helpers
│   ├── v1_seq.cpp        # V1: Sequential greedy baseline (ground truth)
│   ├── v2_naive.cpp      # V2: Round-synchronous parallel rescan (early-neighbour CSR + pruning)
│   ├── v3_tas.cpp        # V3: Padded TAS-tree wake-up + reverse-edge index + chunked worklist
│   ├── v4_atomic.cpp     # V4: Atomic-counter wake-up (per-vertex fetch_sub + CAS)
│   ├── main.cpp          # Benchmark harness CLI (warmup, median, CSV, frontier profiles)
│   └── convert.cpp       # Utility to convert text edge lists to binary .csr cache
├── tests/
│   ├── test_small.cpp    # Matrix oracle + hand-built + random + R-MAT/ER multi-thread suite
│   └── test_loader.cpp   # CSR parser, dedupe, self-loop removal, and binary cache tests
├── data/
│   ├── sample_worked6.txt  # 6-vertex path worked example
│   └── sample_rmat12.txt   # Offline R-MAT sample edge list (2,987 active vertices, 26,743 edges)
├── scripts/
│   ├── download_data.py  # Downloads & verifies SNAP graphs (web-Google, roadNet-CA, com-lj)
│   ├── run_all.sh        # Full benchmark sweep script
│   ├── summarize.py      # Prints median time, speedup vs V1, self-speedup, efficiency
│   └── plot.py           # Generates PNG speedup, work, atomic, memory, and profile plots
├── results/
│   ├── all.csv           # Unified V1-V4 benchmark dataset
│   ├── plots/            # Generated comparison PNGs
│   └── profiles/         # Per-round frontier size traces
├── report/               # Detailed design & implementation notes
├── report.pdf            # Final Technical Report
├── presentation.pdf      # Presentation Slides
├── demo-links.md         # Live demonstration commands and demo link notes
└── Makefile
```

---

## 2. Dependencies and Toolchain

- **Compiler:** GCC/G++ with C++17 and OpenMP support (tested with `g++ 14.2.0` on Windows 11 MSYS2 UCRT64 and GCC on Linux)
- **Build tool:** GNU Make (optional on Windows if compiling directly with `g++`)
- **Python 3** (`>= 3.8`) with `matplotlib` (optional, only for `scripts/plot.py` and `scripts/download_data.py`)
- **No external C++ libraries** are required.

---

## 3. Compilation

### Using GNU Make (Linux / macOS / MSYS2)
```sh
make
make check
```
Build flags used by the `Makefile`:
```sh
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra
```

### Direct Compilation with `g++` (Windows PowerShell / without `make`)
```powershell
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra src/main.cpp src/graph.cpp src/gen.cpp src/prio.cpp src/checker.cpp src/v1_seq.cpp src/v2_naive.cpp src/v3_tas.cpp src/v4_atomic.cpp -o mis.exe
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Isrc tests/test_loader.cpp src/graph.cpp src/gen.cpp src/prio.cpp src/checker.cpp src/v1_seq.cpp src/v2_naive.cpp src/v3_tas.cpp src/v4_atomic.cpp -o test_loader.exe
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -Isrc tests/test_small.cpp src/graph.cpp src/gen.cpp src/prio.cpp src/checker.cpp src/v1_seq.cpp src/v2_naive.cpp src/v3_tas.cpp src/v4_atomic.cpp -o test_small.exe
g++ -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra src/convert.cpp src/graph.cpp src/gen.cpp src/prio.cpp src/checker.cpp src/v1_seq.cpp src/v2_naive.cpp src/v3_tas.cpp src/v4_atomic.cpp -o convert.exe
```

---

## 4. Execution Instructions

### 4.1 Correctness Verification
```sh
./test_loader
./test_small
```
`test_small` validates every parallel variant (`v2`, `v3`, `v4`) across `1, 2, 4, 8` threads against both V1 (`mis_v1`) and an independent adjacency-matrix oracle (`oracle_matrix`), checking independence, maximality, exact membership equality, and per-variant round determinism.

### 4.2 Running Benchmarks (`mis`)
```sh
# Compare all 4 variants on an offline sample graph
./mis --graph file:data/sample_rmat12.txt --order random --version all --threads 1,2,4,8 --runs 5 --warmup 1

# Run synthetic graphs (ER, R-MAT, Grid, Path, Ring)
./mis --graph er:200000:10 --order random --version all --threads 1,2,4,8 --runs 5 --warmup 1 --csv results/all.csv
./mis --graph rmat:19:16 --order random --version all --threads 1,2,4,8 --runs 5 --warmup 1 --csv results/all.csv

# Adversarial dependency chain (V2 times out due to O(D*m) rescanning; V3 completes via fast-path)
./mis --graph path:50000 --order identity --version all --threads 1,2,4,8 --runs 3 --warmup 1 --timeout 5
```

### 4.3 Optional SNAP Datasets
```sh
python3 scripts/download_data.py web-Google --convert
./mis --graph bin:data/web-Google.csr --order random --version all --threads 1,2,4,8 --runs 5 --warmup 1
```

### 4.4 Summarizing & Plotting Results
```sh
python3 scripts/summarize.py results/all.csv
python3 scripts/plot.py results/all.csv --order random --out results/plots
```

---

## 5. Input Format and Expected Output

### Input Formats
- **Text Edge List (`file:<path>`):** SNAP-compatible undirected or directed edge list (`#` / `%` comment lines ignored, whitespace or comma separated, optional trailing weight columns ignored). Automatically symmetrized, deduplicated, self-loop free, sorted into CSR, and compacted to `0..n-1`.
- **Binary Cache (`bin:<path>.csr`):** Pre-converted binary CSR generated by `./convert <in.txt> <out.csr>`.
- **Synthetic Specs:** `er:<n>:<avgdeg>`, `rmat:<scale>:<avgdeg>`, `grid:<rows>:<cols>`, `path:<n>`, `ring:<n>`.
- **Priority Orders (`--order`):** `random` (uniform permutation), `degdesc` (descending degree with random tie-break), `identity` (`pi[v] = v`, adversarial on paths).

### Expected Output
`make check` outputs:
```text
loader tests: 0 failures
81480 checks, 0 failures
```
(`81,480` checks with default `2000` random trials, or `8,220` checks with `./test_small 250`.)

`./mis` prints a summary table and appends rows to `--csv` with columns:
`version,graph,order,n,m,max_deg,threads,run,time_ms,init_ms,core_ms,rounds,edge_exams,atomic_ops,extra_bytes,mis_size,status`

Example console output (`er:200000:10`, `--order random`):
```text
graph=er:200000:10 order=random n=200000 m=999976 maxdeg=27
ver    threads     median_ms    init_ms     rounds    speedup     edge_exams status
v1     1               42.25       1.14     200000       1.00        1028240 ok
v2     4               68.00      48.53         20       0.62        1188831 ok
v3     4              213.16     114.69         14       0.20         999976 ok
v4     4               72.88      33.89         14       0.58         999976 ok
```
