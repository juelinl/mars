#!/usr/bin/env python3
"""Chimera-CPU (the paper's CPU baseline) from an experiment's results, printed beside the paper's values: Table 4's
Chimera-CPU rows. All-DRAM QPS (block dram, 96 lanes of one thread with hyperthreading on, as MARS's all-DRAM row:
median over the repeats) and peak memory (largest peak PSS over the repeats); all-SSD QPS (block ssd, the Recall@100
0.95 setting: median) and peak memory (block mem: the 0.95 setting alone, largest). Speedup is relative to LEMUR's
throughput in the paper's Table 4. A paper value not yet measured (an empty cell in reference/chimera_cpu.tsv) prints
"pending". (Figure 1a's Chimera-CPU bar: py/figure1.py.)
Writes OUT/chimera_cpu.tsv (every number).
    python3 script/py/chimera_cpu.py OUT          (OUT: the experiment's output directory, $ROOT/results/chimera_cpu)
"""
import csv, glob, json, os, statistics, sys
import reference

OUT = sys.argv[1]
DATASETS = ("lotte", "hotpot", "msmarco")
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
# LEMUR's throughput in Table 4 (Recall@100 0.95), the speedups' base
LEMUR_QPS = {r["dataset"]: float(r["qps"]) for r in reference.values("table4") if r["system"] == "lemur"}
plans = reference.joined("chimera_cpu", ("dataset", "block", "target"))
plan = lambda d, b, t="0.95": next(p for p in plans if p["dataset"] == d and p["block"] == b and p["target"] == t)
setting = lambda p: p["plan_row"].split()[0]


def runs(d, block, name):  # [(qps, R@100, peak GiB, out file)] over the repeats, for one setting
    res = []
    for f in sorted(glob.glob(f"{OUT}/{d}/{block}-r[0-9]*.sum.tsv")):
        for r in csv.DictReader(open(f), delimiter="\t"):
            if r["setting"] == name:
                mem = f[:-len(".sum.tsv")] + ".mem.json"
                gib = json.load(open(mem))["pss_total_gib"] if os.path.exists(mem) else None
                res.append((float(r["qps"]), float(r["R@100"]), gib, f[:-len(".sum.tsv")] + ".out"))
    return res


tsv = [("item", "dataset", "value", "measured", "paper", "repeats", "min_R@100")]
fmt = lambda x, f: "-" if x is None else format(x, f)
print("Table 4: Chimera-CPU (AVX-512 + dense aggregation), Recall@100 >= 0.95 (paper under each value)")
print(f"{'':10s}" + "".join(f"{NAMES[d]:>27s}" for d in DATASETS))
print(f"{'':10s}" + "".join(f"{'QPS':>9s}{'Speedup':>9s}{'GiB':>9s}" for _ in DATASETS))
for label, qblock, mblock in (("all-DRAM", "dram", "dram"), ("all-SSD", "ssd", "mem")):
    got, paper = [], []
    for d in DATASETS:
        pq, pm = plan(d, qblock), plan(d, mblock)
        q, m = runs(d, qblock, setting(pq)), runs(d, mblock, setting(pm))
        qps = statistics.median(x[0] for x in q) if q else None
        gib = max(x[2] for x in m if x[2] is not None) if any(x[2] is not None for x in m) else None
        rec = min((x[1] for x in q), default=None)
        got.append((qps, None if qps is None else qps / LEMUR_QPS[d], gib))
        pqps = float(pq["paper_qps"]) if pq["paper_qps"] else None
        paper.append((pqps, None if pqps is None else pqps / LEMUR_QPS[d],
                      float(pm["paper_gib"]) if pm["paper_gib"] else None))
        tsv.append(("table4 " + label + " qps", d, setting(pq), fmt(qps, ".1f"), pq["paper_qps"] or "pending",
                    str(len(q)), fmt(rec, ".4f")))
        tsv.append(("table4 " + label + " gib", d, setting(pm), fmt(gib, ".2f"), pm["paper_gib"] or "pending",
                    str(len(m)), ""))
        if rec is not None and rec < 0.95:
            print(f"note: {label} {d}: {setting(pq)} reached Recall@100 {rec:.4f} in some repeat")
    gfmt = lambda g: fmt(g, ".0f" if g is not None and g >= 10 else ".1f")  # as the paper prints GiB (whole numbers above 10)
    qfmt = lambda q: "-" if q is None else f"{int(q + 0.5):,}"  # half up, as the paper prints QPS (910.5 -> 911)
    print(f"  {label:8s}" + "".join(f"{qfmt(q):>9s}{fmt(s, '.1f') + ('' if s is None else 'x'):>9s}{gfmt(g):>9s}" for q, s, g in got))
    pend = lambda x, f: "pending" if x is None else format(x, f)
    print(f"  {'  paper':8s}" + "".join(f"{'pending' if q is None else qfmt(q):>9s}{pend(s, '.1f') + ('' if s is None else 'x'):>9s}"
                                        f"{'pending' if g is None else gfmt(g):>9s}" for q, s, g in paper))

with open(f"{OUT}/chimera_cpu.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/chimera_cpu.tsv")
