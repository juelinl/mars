#!/usr/bin/env python3
"""Table 7 from an experiment's results: reranking in the hybrid at Recall@100 >= 0.99. Per corpus and row, the SSD MB
read per query (mean over the repeats) and the throughput (median over the repeats), beside the paper's; then the
section's derived numbers: the adaptive shortlist's read and throughput change over the fixed one, and progressive
reranking's read change at the same settings. Writes OUT/table7.tsv.
    python3 script/py/table7.py OUT          (OUT: the experiment's output directory, $ROOT/results/table7)
"""
import csv, glob, statistics, sys
import reference

OUT = sys.argv[1]
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
plans = reference.joined("table7", ("dataset", "target", "row"))
cells, order = {}, list(dict.fromkeys(p["row"] for p in plans))
for d in NAMES:
    for i, p in enumerate((p for p in plans if p["dataset"] == d), 1):
        s = p["plan_row"].split()[0]
        q, mb, rec = [], [], []
        for f in sorted(glob.glob(f"{OUT}/{d}/row{i}-r[0-9]*.sum.tsv")):
            for r in csv.DictReader(open(f), delimiter="\t"):
                if r["setting"] == s:
                    q.append(float(r["qps"])); mb.append(float(r["MB"])); rec.append(float(r["R@100"]))
        cells[(d, p["row"])] = {"plan": p, "qps": statistics.median(q) if q else None,
                                "mb": statistics.mean(mb) if mb else None, "rec": min(rec) if rec else None, "runs": len(q)}
fmt = lambda x, f: "-" if x is None else format(x, f)
tsv = [("dataset", "row", "setting", "runs", "mb", "qps", "min_R@100", "paper_mb", "paper_qps")]
print("Table 7: reranking in the hybrid at Recall@100 >= 0.99: SSD MB read per query and QPS (paper under each row)")
print(f"  {'':26s}" + "".join(f"{NAMES[d]:>18s}" for d in NAMES))
for row in order:
    got = [cells.get((d, row)) for d in NAMES]
    print(f"  {row:26s}" + "".join(f"{fmt(c and c['mb'], '.1f'):>9s}{fmt(c and c['qps'], ',.0f'):>9s}" for c in got))
    print(f"  {'  paper':26s}" + "".join(f"{float(c['plan']['paper_mb']):>9.1f}{float(c['plan']['paper_qps']):>9,.0f}"
                                         for c in got if c))
    for d, c in zip(NAMES, got):
        if c:
            tsv.append((d, row, c["plan"]["plan_row"].split()[0], str(c["runs"]), fmt(c["mb"], ".2f"), fmt(c["qps"], ".1f"),
                        fmt(c["rec"], ".4f"), c["plan"]["paper_mb"], c["plan"]["paper_qps"]))
            if c["rec"] is not None and c["rec"] < 0.99:
                print(f"note: {NAMES[d]} {row}: Recall@100 {c['rec']:.4f} in some repeat")
fixed, adapt, prog = order
def derived(get):
    out = []
    for d in NAMES:
        try:
            f, a, g = (get(d, r) for r in (fixed, adapt, prog))
            out.append((100 * (1 - a[0] / f[0]), 100 * (a[1] / f[1] - 1), 100 * (1 - g[0] / a[0])))
        except (TypeError, ZeroDivisionError, KeyError):
            out.append(None)
    return out
got = derived(lambda d, r: (cells[(d, r)]["mb"], cells[(d, r)]["qps"]))
paper = derived(lambda d, r: (float(cells[(d, r)]["plan"]["paper_mb"]), float(cells[(d, r)]["plan"]["paper_qps"])))
print("\nadaptive vs fixed: % fewer MB, % more QPS; progressive vs adaptive: % fewer MB (paper under)")
for label, v in (("measured", got), ("paper", paper)):
    print(f"  {label:10s}" + "".join("        -" if x is None else f"  {x[0]:4.0f} {x[1]:4.0f} {x[2]:4.0f}" for x in v))
with open(f"{OUT}/table7.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/table7.tsv")
