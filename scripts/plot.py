#!/usr/bin/env python3
"""
Plots for the report from the harness CSV (results/all.csv). Needs matplotlib (pip install matplotlib);
without it the script prints the summary table instead.

    python3 scripts/plot.py results/all.csv            # writes PNGs into results/plots/
    python3 scripts/plot.py results/all.csv --order random

Version names follow the repo: v1 = sequential, v2 = naive rescan, v3 = TAS tree, v4 = atomic counter,
vhybrid = best-of-V2/V3 + AVX2 + adaptive hybrid (the proposal's own "V4").
Figures: speedup vs threads (per graph), median time (bars), edge examinations (H1), atomic operations and
extra memory (H2), rounds / dependence depth (H5), and frontier-size profiles if results/profiles exists.
"""
import argparse, csv, glob, os, statistics as st
from collections import defaultdict

NAMES = {"v1": "V1 sequential", "v2": "V2 naive rescan", "v3": "V3 TAS tree", "v4": "V4 atomic counter",
         "vhybrid": "vhybrid (AVX2+adaptive)"}

def load(path, order):
    rows = defaultdict(list); meta = {}
    for r in csv.DictReader(open(path)):
        if order and r["order"] != order:
            continue
        key = (r["graph"], r["order"], r["version"], int(r["threads"]))
        meta[key] = r
        if r["status"] == "ok":
            rows[key].append(float(r["time_ms"]))
    return rows, meta

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="results/all.csv")
    ap.add_argument("--order", default="random")
    ap.add_argument("--out", default="results/plots")
    a = ap.parse_args()
    rows, meta = load(a.csv, a.order)
    med = {k: st.median(v) for k, v in rows.items()}
    graphs = sorted({k[0] for k in meta})
    base = {(k[0], k[1]): m for k, m in med.items() if k[2] == "v1"}
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed (pip install matplotlib); text summary instead:")
        for k in sorted(med):
            g, o, v, t = k
            sp = base.get((g, o), 0) / med[k] if base.get((g, o)) else 0
            print(f"{g:28s} {o:8s} {v} T={t}  {med[k]:10.2f} ms  speedup vs V1 {sp:5.2f}")
        return
    os.makedirs(a.out, exist_ok=True)
    safe = lambda g: g.replace(":", "_").replace("/", "_")
    for g in graphs:
        threads = sorted({k[3] for k in med if k[0] == g and k[2] != "v1"})
        if not threads:
            continue
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for v in ("v2", "v3", "v4", "vhybrid"):
            ys = [base[(g, a.order)] / med[(g, a.order, v, t)] if (g, a.order, v, t) in med and (g, a.order) in base else None for t in threads]
            if any(y is not None for y in ys):
                ax.plot([t for t, y in zip(threads, ys) if y], [y for y in ys if y], marker="o", label=NAMES[v])
        ax.axhline(1, color="gray", ls="--", lw=1, label="V1 sequential")
        ax.set_xlabel("threads"); ax.set_ylabel("speedup vs V1"); ax.set_title(f"{g} ({a.order} order)")
        ax.set_xscale("log", base=2); ax.set_xticks(threads); ax.set_xticklabels(threads); ax.legend(fontsize=8); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(f"{a.out}/speedup_{safe(g)}.png", dpi=150); plt.close(fig)
    # work counters at the largest thread count (H1/H2): edge examinations, atomic ops, extra memory
    for metric, title in (("edge_exams", "edge examinations (H1)"), ("atomic_ops", "atomic read-modify-writes (H2)"),
                          ("extra_bytes", "extra memory, bytes"), ("rounds", "rounds = dependence depth (H5)")):
        fig, ax = plt.subplots(figsize=(1.4 * len(graphs) + 3, 4)); w = 0.16
        for j, v in enumerate(("v1", "v2", "v3", "v4", "vhybrid")):
            ys = []
            for g in graphs:
                ks = [k for k in meta if k[0] == g and k[2] == v]
                ys.append(float(meta[max(ks, key=lambda k: k[3])][metric]) if ks else 0)
            ax.bar([i + j * w for i in range(len(graphs))], ys, w, label=NAMES[v])
        ax.set_xticks([i + 2 * w for i in range(len(graphs))]); ax.set_xticklabels([g.replace(":", "\n", 1) for g in graphs], fontsize=7)
        ax.set_yscale("log"); ax.set_title(title); ax.legend(fontsize=7); ax.grid(alpha=.3, axis="y")
        fig.tight_layout(); fig.savefig(f"{a.out}/{metric}.png", dpi=150); plt.close(fig)
    # frontier-size profiles written by --profile (E7)
    for fn in glob.glob("results/profiles/*_v3_t*.txt"):
        ys = [int(x) for x in open(fn)]
        if len(ys) > 1:
            fig, ax = plt.subplots(figsize=(5.5, 3.5)); ax.plot(ys); ax.set_yscale("log")
            ax.set_xlabel("round"); ax.set_ylabel("frontier size"); ax.set_title(os.path.basename(fn)[:-4], fontsize=8)
            fig.tight_layout(); fig.savefig(f"{a.out}/profile_{os.path.basename(fn)[:-4]}.png", dpi=150); plt.close(fig)
    print(f"plots written to {a.out}/")

if __name__ == "__main__":
    main()
