#!/bin/bash
# Experiment matrix (proposal 5.2/5.4). Run on one machine, plugged in, nothing else running.
# Usage: scripts/run_all.sh [small|full]
set -e
MODE=${1:-small}
export OMP_PROC_BIND=close OMP_PLACES=cores
THREADS=1,2,4,8
RUNS=10
mkdir -p results results/profiles
if [ "$MODE" = small ]; then
  GRAPHS=("er:200000:10" "rmat:17:16" "grid:500:500" "path:200000")
else
  GRAPHS=("er:1000000:10" "er:1000000:50" "rmat:20:16" "rmat:22:16" "grid:1000:1000" "path:1000000" "ring:1000000"
          "file:data/web-Google.txt" "file:data/roadNet-CA.txt" "file:data/com-lj.ungraph.txt")
fi
for G in "${GRAPHS[@]}"; do
  NAME=$(echo "$G" | tr ':/' '__')
  for ORDER in random degdesc; do
    ./mis --graph "$G" --order $ORDER --threads $THREADS --runs $RUNS --csv results/all.csv \
          --profile results/profiles/${NAME}_$ORDER
  done
done
# E7 adversarial: identity order on paths (v2 (naive rescan) may hit the timeout, that is a result)
./mis --graph path:100000 --order identity --threads $THREADS --runs 3 --timeout 60 --csv results/all.csv
