#!/usr/bin/env python3
"""Table 4 from an experiment's results: throughput (QPS) and peak memory (GiB) at Recall@100 >= 0.95, per corpus, for
MARS (all DRAM, hybrid, all SSD), Chimera-CPU (all DRAM, all SSD; from script/run.sh chimera_cpu's results, if any) and
the five baselines; speedup relative to LEMUR. Each cell: the median QPS and the largest peak PSS over the repeats;
the paper's values under each row. Memory is each cell's own run (the setting alone in a fresh process), as in the
paper. Cells missing from the results (e.g. the baselines under --mars-only) show the paper's value, marked *.
Writes OUT/table4.tsv.
    python3 script/py/table4.py OUT          (OUT: the experiment's output directory, $ROOT/results/table4)
"""
import csv, glob, json, os, statistics, sys
import reference

OUT = sys.argv[1]
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
ROWS = [("mars", "dram", "MARS all-DRAM"), ("mars", "hybrid", "MARS hybrid"), ("mars", "ssd", "MARS all-SSD"),
        ("chimera", "dram", "Chimera-CPU all-DRAM"), ("chimera", "ssd", "Chimera-CPU all-SSD"),
        ("lemur", None, "LEMUR"), ("emvb", None, "EMVB"), ("gem", None, "GEM"), ("igp", None, "IGP"),
        ("plaid", None, "PLAID")]
plans = reference.joined("table4", ("dataset", "target", "system", "config"))
cplans = reference.joined("chimera_cpu", ("dataset", "block", "target"))
setting = lambda p: p["plan_row"].split()[0]


def runs(pattern, name):  # [(qps, R@100, peak GiB)] over the repeats, for one setting
    res = []
    for f in sorted(glob.glob(pattern)):
        for r in csv.DictReader(open(f), delimiter="\t"):
            if r["setting"] == name:
                mem = f[:-len(".sum.tsv")] + ".mem.json"
                gib = json.load(open(mem))["pss_total_gib"] if os.path.exists(mem) else None
                res.append((float(r["qps"]), float(r["R@100"]), gib))
    return res


def cell(d, sysname, cfg):  # measured (qps, gib, min recall, runs), paper (qps, gib, printed gib)
    if sysname == "chimera":  # Chimera-CPU: chimera_cpu's results beside this experiment's
        C = os.path.join(os.path.dirname(OUT.rstrip("/")), os.path.basename(OUT.rstrip("/")).replace("table4", "chimera_cpu"))
        qb, mb = ("dram", "dram") if cfg == "dram" else ("ssd", "mem")
        pq = next(p for p in cplans if p["dataset"] == d and p["block"] == qb and p["target"] == "0.95")
        pm = next(p for p in cplans if p["dataset"] == d and p["block"] == mb and p["target"] == "0.95")
        q, m = runs(f"{C}/{d}/{qb}-r[0-9]*.sum.tsv", setting(pq)), runs(f"{C}/{d}/{mb}-r[0-9]*.sum.tsv", setting(pm))
        paper = (float(pq["paper_qps"]), float(pm["paper_gib"]))
    else:
        p = next(p for p in plans if p["dataset"] == d and p["system"] == sysname and (cfg is None or p["config"] == cfg))
        g = f"{p['system']}-{p['config']}".replace("/", "_")
        q = m = runs(f"{OUT}/{d}/{g}-r[0-9]*.sum.tsv", setting(p))
        paper = (float(p["paper_qps"]), float(p["paper_gib"]))
    gibs = [x[2] for x in m if x[2] is not None]
    got = (statistics.median(x[0] for x in q) if q else None, max(gibs) if gibs else None,
           min((x[1] for x in q), default=None), len(q))
    return got, paper


fmt_q = lambda x: "-" if x is None else f"{int(x + 0.5):,}"  # half up, as the paper prints (910.5 -> 911)
fmt_g = lambda x: "-" if x is None else (f"{x:.0f}" if x >= 10 else f"{x:.1f}")  # as Table 4 prints GiB (whole numbers above 10)
tsv = [("dataset", "row", "runs", "qps", "gib", "min_R@100", "speedup", "paper_qps", "paper_gib")]
notes = []
print("Table 4: throughput and peak memory at Recall@100 >= 0.95; speedup relative to LEMUR (paper under each row;"
      " * = the paper's value, not measured here)")
print(f"{'':22s}" + "".join(f"{NAMES[d]:>27s}" for d in NAMES))
print(f"{'':22s}" + "".join(f"{'QPS':>9s}{'Speedup':>9s}{'GiB':>9s}" for _ in NAMES))
cells = {(d, label): cell(d, s, c) for d in NAMES for s, c, label in ROWS}
for s, c, label in ROWS:
    got_line, paper_line = [], []
    for d in NAMES:
        (q, g, rec, n), (pq, pg) = cells[(d, label)]
        (lq, _, _, _), (plq, _) = cells[(d, "LEMUR")]
        lemur = lq if lq is not None else plq
        star_q, star_g = ("" if q is not None else "*"), ("" if g is not None else "*")
        shown_q, shown_g = (q if q is not None else pq), (g if g is not None else pg)
        got_line.append(f"{fmt_q(shown_q) + star_q:>9s}{shown_q / lemur:>8.1f}x{fmt_g(shown_g) + star_g:>9s}")
        paper_line.append(f"{fmt_q(pq):>9s}{pq / plq:>8.1f}x{fmt_g(pg):>9s}")
        if rec is not None and rec < 0.95:
            notes.append(f"{label} {NAMES[d]}: Recall@100 {rec:.4f} in some repeat (below the target)")
        tsv.append((d, label, str(n), "" if q is None else f"{q:.1f}", "" if g is None else f"{g:.2f}",
                    "" if rec is None else f"{rec:.4f}", f"{shown_q / lemur:.2f}", f"{pq}", f"{pg}"))
    print(f"  {label:20s}" + "".join(got_line))
    print(f"  {'  paper':20s}" + "".join(paper_line))
for n in notes:
    print(f"note: {n}")
with open(f"{OUT}/table4.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/table4.tsv")
