#!/usr/bin/env python3
"""Table 6 from an experiment's results: with every tier on SSD, each row's throughput relative to the first row
(Chimera-CPU; median throughput over the repeats, as the paper), at Recall@100 0.95 and 0.99 on the three corpora.
Prints the table with the paper's ratios under each row and flags every cell whose setting missed its target in some
repeat; writes OUT/table6.tsv (every cell) and OUT/table6-rows.tex (the table body in the paper's format: rules after
the CPU-execution and placement groups; bold: the default configuration, the last row).
    python3 script/py/table6.py OUT          (OUT: the experiment's output directory, $ROOT/results/table6)
"""
import csv, glob, statistics, sys
import reference

OUT = sys.argv[1]
DATASETS = ("lotte", "hotpot", "msmarco")
TARGETS = ("0.95", "0.99")
RULES_AFTER = (2, 5)  # the paper's groups: CPU execution (rows 1-2), placement (3-5), reranking (6-7)
plans = reference.joined("table6", ("dataset", "block", "row", "target"))
setting = lambda p: p["plan_row"].split()[0]

cells, order = {}, list(dict.fromkeys(p["row"] for p in plans))  # (row, dataset, target) -> dict
for d in DATASETS:
    rows = list(dict.fromkeys(p["row"] for p in plans if p["dataset"] == d))
    for i, row in enumerate(rows, 1):  # table6.sh's process for row i: OUT/<d>/ssd/row<i>-r<rep>
        for p in (p for p in plans if p["dataset"] == d and p["row"] == row):
            q, rec = [], []
            for f in sorted(glob.glob(f"{OUT}/{d}/ssd/row{i}-r[0-9]*.sum.tsv")):
                for r in csv.DictReader(open(f), delimiter="\t"):
                    if r["setting"] == setting(p):
                        q.append(float(r["qps"]))
                        rec.append(float(r["R@100"]))
            cells[(row, d, p["target"])] = {"plan": p, "qps": statistics.median(q) if q else None, "runs": len(q),
                                            "recall": min(rec) if rec else None}

rows_tex, notes = [], []
tsv = [("row", "dataset", "target", "setting", "runs", "qps", "min_R@100", "ratio", "paper_qps", "paper_ratio")]
cols = [(d, t) for d in DATASETS for t in TARGETS]
print("Table 6: throughput with every tier on SSD as techniques are added, relative to Chimera-CPU (median over the "
      "repeats); the paper's ratios under each row")
print(f"{'':36s}" + "".join(f"{d[:7] + ' ' + t:>15s}" for d, t in cols))
for k, row in enumerate(order, 1):
    ratio, pratio = {}, {}
    for d, t in cols:
        c, first = cells.get((row, d, t)), cells.get((order[0], d, t))
        if c is None:
            continue
        ratio[(d, t)] = c["qps"] / first["qps"] if c["qps"] and first["qps"] else None
        pratio[(d, t)] = float(c["plan"]["paper_qps"]) / float(first["plan"]["paper_qps"])
        if c["recall"] is not None and c["recall"] < float(t):
            notes.append(f"{row}, {d} {t}: {setting(c['plan'])} reached Recall@100 {c['recall']:.4f} in some repeat")
        tsv.append((row, d, t, setting(c["plan"]), str(c["runs"]), "" if c["qps"] is None else f"{c['qps']:.1f}",
                    "" if c["recall"] is None else f"{c['recall']:.4f}",
                    "" if ratio[(d, t)] is None else f"{ratio[(d, t)]:.3f}", c["plan"]["paper_qps"],
                    f"{pratio[(d, t)]:.3f}"))
    shown = ["-" if ratio.get(c) is None else format(ratio[c], ".2f") for c in cols]
    print(f"  {row:34s}" + "".join(f"{v:>15s}" for v in shown))
    print(f"  {'  paper':34s}" + "".join(f"{pratio.get(c, 0):>15.2f}" for c in cols))
    last = k == len(order)
    cell = lambda c: "--" if ratio.get(c) is None else (f"\\textbf{{{ratio[c]:.2f}}}" if last else f"{ratio[c]:.2f}")
    label = f"\\quad {row}" if row.startswith("+") else row.replace("Chimera-CPU", "\\baseline")
    rows_tex.append(f"{label} & " + " & ".join(cell(c) for c in cols) + " \\\\")
    if k in RULES_AFTER:
        rows_tex.append("\\midrule")
for n in notes:
    print(f"note: {n}")
with open(f"{OUT}/table6.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
with open(f"{OUT}/table6-rows.tex", "w") as f:
    f.writelines(r + "\n" for r in rows_tex)
print(f"\nwrote {OUT}/table6.tsv and {OUT}/table6-rows.tex")
