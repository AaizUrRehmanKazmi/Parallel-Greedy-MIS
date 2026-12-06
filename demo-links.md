# Demonstration Guide & Links

**Course:** Parallel and Distributed Computing (CS3006), Section D  
**Team:** Team Deadlock

## Demo Video / Recording Link
- *Live / Recorded Walkthrough Link:* *(Insert Google Drive / Loom / YouTube link here before final submission if recording a video demo)*

---

## Live Demonstration Steps (Compilation, Correctness, and Performance)

### 1. Build All Targets
```sh
make
```
*(Or on Windows without `make`, see direct `g++` commands in `README.md`.)*

### 2. Correctness Validation (`test_loader` & `test_small`)
```sh
./test_loader
./test_small 250
```
Expected output:
```text
loader tests: 0 failures
8220 checks, 0 failures
```
- Confirms CSR construction (deduplication, self-loop removal, binary cache roundtrip).
- Confirms `v2`, `v3`, and `v4` match sequential `v1` and an independent adjacency-matrix oracle (`oracle_matrix`) bit-for-bit across `1, 2, 4, 8` threads, including the 6-vertex worked example (`data/sample_worked6.txt`).

### 3. Offline Sample Graph Execution
```sh
./mis --graph file:data/sample_rmat12.txt --order random --version all --threads 1,2,4,8 --runs 5 --warmup 1
```
All four variants (`v1`, `v2`, `v3`, `v4`) report `status = ok` and exact matching `mis_size`, with `v3` and `v4` completing in `9` rounds and `26,743` edge examinations (`1.0x m`).

### 4. Key Experimental Comparisons
1. **Work-Efficiency & Atomic Contention (`rmat:19:16`, `--order random`):**
   ```sh
   ./mis --graph rmat:19:16 --order random --version all --threads 1,2,4,8 --runs 5 --warmup 1
   ```
   - `v2` takes `27` rounds and `2,900,823` edge examinations; `v3` and `v4` both finish in `13` rounds with `3,983,815` (`1.0x m`) directed edge examinations.
   - `v3` issues **`876,534`** atomic TAS operations vs. `v4`'s **`3,404,002`** atomic decrements (**3.88x fewer atomic RMWs**).

2. **Adversarial Deep Dependency Chain (`path:50000`, `--order identity`):**
   ```sh
   ./mis --graph path:50000 --order identity --version all --threads 1,2,4,8 --runs 3 --warmup 1 --timeout 5
   ```
   - `v2` times out (`> 5000 ms`) due to $O(D \cdot m)$ rescanning (`77M–221M` edge exams).
   - `v4` times out at 2, 4, and 8 threads due to `50,000` per-round OpenMP barriers.
   - `v3` completes cleanly across all thread counts (`25.15 ms` at 4 threads) thanks to its adaptive sequential fast-path.

### 5. Reproducing Summary Tables & Plots
```sh
python3 scripts/summarize.py results/all.csv
python3 scripts/plot.py results/all.csv --order random --out results/plots
```
