# Parallel Greedy MIS

## Requirements

- GCC/G++ with C++17 and OpenMP support
- GNU Make
- Python 3 only for the optional dataset download scripts

There are no third-party C++ libraries. On Debian/Ubuntu, install the compiler and
build tools with `sudo apt install build-essential`.

## Build and verify

From the repository root:

```sh
make
make check
```

`make` builds `mis`, `convert`, and the test executables. `make check` runs the
graph-loader tests and the small-graph correctness suite.

Run the sequential baseline (v1) on a generated graph:

```sh
./mis --graph path:10000 --order random --version v1 \
  --threads 1 --runs 3 --warmup 1
```

Other useful generated graph inputs include `er:200000:10`, `rmat:17:16`,
`grid:500:500`, `path:200000`, and `ring:200000`. `--version all` runs every
variant; use `--version v1` when you only need the baseline.

## Using SNAP datasets

The `data/` directory is intentionally not tracked. To download one dataset and
create the faster binary CSR cache:

```sh
python3 scripts/download_data.py web-Google --convert
./mis --graph bin:data/web-Google.csr --order random --version v1 \
  --threads 1 --runs 3 --warmup 1
```

`make` must be run first because `--convert` uses the `convert` executable.
Alternatively, convert an existing edge-list file directly:

```sh
./convert data/web-Google.txt data/web-Google.csr
```

The repository's loader also accepts text directly, for example
`--graph file:data/web-Google.txt`.

## Implementing v2-v4

Each variant has the same interface declared in `src/mis.hpp`:

```cpp
MisResult mis_vN(const CSR&, const std::vector<uint32_t>&,
                 const Params&, Stats&);
```

`pi[v]` is the priority rank of vertex `v` (smaller means earlier), and each
implementation must return exactly the same membership vector as v1 for that
graph and priority order. The assigned implementation files contain algorithm
notes and required statistics:

- v2: `src/v2_naive.cpp` (round-based neighbor rescan)
- v3: `src/v3_tas.cpp` (TAS-tree wake-up)
- v4: `src/v4_atomic.cpp` (atomic-counter wake-up)

After implementing a variant, rebuild and run `make check`. The suite checks
results against v1 over hand-built and random graphs and thread counts 1, 2, 4,
and 8. Until a placeholder is replaced, the suite can still exit successfully;
its `NOTE: ... placeholder (stub) variants` line means those variants have not
passed as implementations yet.

To run one implemented variant from the benchmark harness:

```sh
./mis --graph er:200000:10 --order random --version v2 \
  --threads 1,2,4,8 --runs 5 --warmup 1
```

Replace `v2` with `v3` or `v4` as appropriate. The harness checks each result
against v1 by default.
