#!/usr/bin/env python3
"""Median time per (graph, order, version, threads) with speedup vs v1 and self-speedup vs 1 thread."""
import csv, sys, statistics as st
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results/all.csv"
rows = defaultdict(list)
meta = {}
for r in csv.DictReader(open(path)):
    key = (r["graph"], r["order"], r["version"], int(r["threads"]))
    if r["status"] == "ok":
        rows[key].append(float(r["time_ms"]))
    meta[key] = r
base = {k[:2]: st.median(v) for k, v in rows.items() if k[2] == "v1"}
one = {k[:3]: st.median(v) for k, v in rows.items() if k[3] == 1}
print("graph,order,version,threads,median_ms,speedup_vs_v1,self_speedup,efficiency,rounds,edge_exams,atomic_ops,extra_MB")
for k in sorted(meta):
    g, o, v, t = k
    if k not in rows:
        print(f"{g},{o},{v},{t},-,-,-,-,{meta[k]['rounds']},-,-,- ({meta[k]['status']})"); continue
    m = st.median(rows[k])
    sp = base.get((g, o), 0) / m if base.get((g, o)) else 0
    ss = one.get((g, o, v), 0) / m if one.get((g, o, v)) else 0
    print(f"{g},{o},{v},{t},{m:.2f},{sp:.2f},{ss:.2f},{ss/t:.2f},{meta[k]['rounds']},"
          f"{meta[k]['edge_exams']},{meta[k]['atomic_ops']},{int(meta[k]['extra_bytes'])/1e6:.1f}")
