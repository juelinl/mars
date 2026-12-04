#!/usr/bin/env python3
"""Section 7.7 from an experiment's results: all-SSD MARS's Recall@100 on held-out set 2 at the settings selected on set 1
for each target (median over the repeats; the runs are deterministic), beside the paper's; bold in the paper (here
'MISS') marks a missed target. Also prints each setting's throughput (not in the table). Writes OUT/unseen.tsv.
    python3 script/py/unseen.py OUT          (OUT: the experiment's output directory, $ROOT/results/unseen)
"""
import csv, glob, statistics, sys
import reference

OUT = sys.argv[1]
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
plans = reference.joined("unseen", ("dataset", "target"))
tsv = [("dataset", "target", "setting", "runs", "R@100", "qps", "paper_R@100")]
print("Section 7.7: Recall@100 of all-SSD MARS on unseen queries (held-out set 2); the paper's under each row")
print(f"{'Target':10s}" + "".join(f"{NAMES[d]:>12s}" for d in NAMES))
cells = {}
for p in plans:
    s = p["plan_row"].split()[0]
    r, q = [], []
    for f in sorted(glob.glob(f"{OUT}/{p['dataset']}/mars-ssd-r[0-9]*.sum.tsv")):
        for x in csv.DictReader(open(f), delimiter="\t"):
            if x["setting"] == s:
                r.append(float(x["R@100"])); q.append(float(x["qps"]))
    cells[(p["dataset"], p["target"])] = (statistics.median(r) if r else None, statistics.median(q) if q else None,
                                          len(r), float(p["paper_r100"]))
    tsv.append((p["dataset"], p["target"], s, str(len(r)), "" if not r else f"{statistics.median(r):.4f}",
                "" if not q else f"{statistics.median(q):.1f}", p["paper_r100"]))
mark = lambda v, t: "-" if v is None else f"{v:.3f}" + (" MISS" if v < float(t) else "")
for t in ("0.95", "0.98"):
    print(f"{t:10s}" + "".join(f"{mark(cells.get((d, t), (None,))[0], t):>12s}" for d in NAMES))
    print(f"{'  paper':10s}" + "".join(f"{mark(cells[(d, t)][3], t) if (d, t) in cells else '-':>12s}" for d in NAMES))
print("throughput (QPS, median): " + "; ".join(f"{NAMES[d]} {t} {c[1]:,.0f}" for (d, t), c in cells.items() if c[1]))
with open(f"{OUT}/unseen.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/unseen.tsv")
