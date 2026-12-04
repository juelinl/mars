#!/usr/bin/env python3
"""Table 5 from an experiment's results: per corpus, throughput and relevance of LEMUR (the fastest in-memory engine),
WARP on its own XTR encoder, and all-SSD MARS at the setting that matches or exceeds LEMUR's relevance; speedups
relative to LEMUR. Throughput is each cell's median over the repeats (as the paper); relevance is scored from the
first repeat's returned documents with py/relevance.py against the corpus's labels (Success@5 LoTTE, nDCG@10
HotpotQA, MRR@10 MS MARCO). Prints the table with the paper's values under it; writes OUT/table5.tsv.
Cells not measured (e.g. the baselines under --mars-only) show the paper's values, marked *.
    python3 script/py/table5.py OUT          (OUT: the experiment's output directory, $ROOT/results/table5)
"""
import csv, glob, os, statistics, sys
import reference

OUT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA", os.path.join(HERE, "..", "..", "dataset"))
sys.path.insert(0, HERE)
import relevance  # noqa: E402

NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
METRIC = {"lotte": "Success@5", "hotpot": "nDCG@10", "msmarco": "MRR@10"}
COLS = (("lemur", "LEMUR"), ("warp", "WARP-XTR"), ("mars", "MARS all-SSD"))
qrels = lambda d: f"{DATA}/{d}/raw/test/qrels.tsv" if d == "hotpot" else f"{DATA}/{d}/raw/qrels.tsv"
plans = reference.joined("table5", ("dataset", "target", "system"))
cells = {}
for p in plans:
    d, s = p["dataset"], p["plan_row"].split()[0]
    g = f"{p['system']}-{p['config'].replace('/', '_')}"
    qps, rel = [], None
    files = sorted(glob.glob(f"{OUT}/{d}/{g}-r[0-9]*.sum.tsv"))
    for f in files:
        qps += [float(r["qps"]) for r in csv.DictReader(open(f), delimiter="\t") if r["setting"] == s]
    if files and os.path.exists(qrels(d)) and os.path.exists(files[0][:-len(".sum.tsv")] + ".out"):
        m, n = relevance.scores(qrels(d), files[0][:-len(".sum.tsv")] + ".out").get(s, ({}, 0))
        rel = m[METRIC[d]] if n else None
    cells[(d, p["system"])] = {"plan": p, "qps": statistics.median(qps) if qps else None, "rel": rel, "runs": len(qps)}

fmt_q = lambda x: f"{int(x + 0.5):,}"  # half up, as the paper prints (348.5 -> 349)
tsv = [("dataset", "system", "setting", "runs", "qps", "relevance", "speedup", "paper_qps", "paper_relevance")]
print("Table 5: throughput and relevance; speedup relative to LEMUR (paper under each row; * = the paper's value)")
print(f"{'':10s}" + "".join(f"{label:>27s}" for _, label in COLS))
print(f"{'Corpus':10s}" + "".join(f"{'QPS':>9s}{'Speedup':>9s}{'Rel.':>9s}" for _ in COLS))
for d in NAMES:
    if not any(k[0] == d for k in cells):
        continue
    got, paper = [], []
    lq = cells[(d, "lemur")]["qps"] or float(cells[(d, "lemur")]["plan"]["paper_qps"])
    plq = float(cells[(d, "lemur")]["plan"]["paper_qps"])
    for sysname, _ in COLS:
        c = cells[(d, sysname)]
        pq, pr = float(c["plan"]["paper_qps"]), float(c["plan"]["paper_rel"])
        q = c["qps"] if c["qps"] is not None else pq
        r = c["rel"] if c["rel"] is not None else pr
        got.append(f"{fmt_q(q) + ('' if c['qps'] is not None else '*'):>9s}{q / lq:>8.1f}x"
                   f"{f'{r:.2f}' + ('' if c['rel'] is not None else '*'):>9s}")
        paper.append(f"{fmt_q(pq):>9s}{pq / plq:>8.1f}x{pr:>9.2f}")
        tsv.append((d, sysname, c["plan"]["plan_row"].split()[0], str(c["runs"]),
                    "" if c["qps"] is None else f"{c['qps']:.1f}", "" if c["rel"] is None else f"{c['rel']:.4f}",
                    f"{q / lq:.2f}", c["plan"]["paper_qps"], c["plan"]["paper_rel"]))
    print(f"{NAMES[d]:10s}" + "".join(got))
    print(f"{'  paper':10s}" + "".join(paper))
    m = cells[(d, "mars")]
    if m["rel"] is not None and cells[(d, "lemur")]["rel"] is not None and m["rel"] < cells[(d, "lemur")]["rel"]:
        print(f"note: {NAMES[d]}: MARS's relevance {m['rel']:.4f} is below LEMUR's {cells[(d, 'lemur')]['rel']:.4f}")
with open(f"{OUT}/table5.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/table5.tsv")
