#!/usr/bin/env python3
"""Figure 1 from an experiment's results (MS MARCO, Recall@100 >= 0.95), printed beside the paper's values; drawn to
OUT/figure1.pdf when matplotlib is installed; OUT/figure1.tsv holds every number.
  (a) CPU time per query and stage, index in DRAM, one query per core: the mean over a run's queries, then over the
      repeats. LEMUR (its stage timers): graph search (candidates) and reranking (+ query encoding, not drawn).
      Chimera-CPU and MARS (--profile rows), as the paper groups them: IVF search = stages ivf_route + ivf_scan
      without the scan's per-token merge; merge = that merge + stage merge; document-level filtering = stage
      doc_filter; reranking = stage rerank. Totals: the measured time per query.
  (b) the read rate (GB/s) MARS's all-DRAM throughput (mean over the repeats) would need with every tier on SSD:
      MB per query and tier with every tier on SSD (full eight-bit reranking) times that throughput; beside the
      drives' peak read rate (fio).
    python3 script/py/figure1.py OUT          (OUT: the experiment's output directory, $ROOT/results/figure1)
"""
import csv, glob, json, os, statistics, sys
import reference

OUT = sys.argv[1]
D = "msmarco"
STAGES = ("IVF search", "Merge", "Document-level filtering", "Reranking")
# The paper's Figure 1 (reference/figure1.tsv): (a) ms per stage and total, per bar; (b) the all-DRAM throughput, the
# MB per query and tier with every tier on SSD, and the drives' fio read rate
ref = reference.values("figure1")
PAPER_A = {}
for r in (r for r in ref if r["panel"] == "a"):
    PAPER_A.setdefault(r["bar"], {})[r["item"]] = float(r["value"])
PAPER_B = {"drives" if r["bar"] == "Drives" else r["item"]: float(r["value"]) for r in ref if r["panel"] == "b"}
TIERS = (("IVF", "ivf_scan"), ("Flat", "doc_filter"), ("Residual", "rerank"))
plans = reference.plans("figure1")
group = lambda p: f"{p['panel']}-{p['system']}-{p['config']}".replace("/", "_").replace("+", "_")
by_bar = {p["bar"]: p for p in plans}


def rows(path, setting):
    return [r for r in (json.loads(l) for l in open(path) if l.startswith('{"query"')) if r.get("config") == setting]


def stage_means(bar):
    p = by_bar.get(bar)
    if p is None:
        return None
    s, per = p["plan_row"].split()[0], []
    for f in sorted(glob.glob(f"{OUT}/{D}/{group(p)}-r[0-9]*.out")):
        rs = rows(f, s)
        if not rs:
            continue
        n = len(rs)
        if p["system"] == "lemur":
            per.append({"Graph search": sum(r["lemur_ms"]["candidates"] for r in rs) / n,
                        "Reranking": sum(r["lemur_ms"]["rerank"] for r in rs) / n,
                        "Total": sum(r["ms"] for r in rs) / n})
        else:
            st = lambda r, x: r["stages"].get(x, {}).get("ms", 0.0)
            merge = lambda r: r.get("stage1_regroup_work_ms", 0.0)
            per.append({"IVF search": sum(st(r, "ivf_route") + st(r, "ivf_scan") - merge(r) for r in rs) / n,
                        "Merge": sum(merge(r) + st(r, "merge") for r in rs) / n,
                        "Document-level filtering": sum(st(r, "doc_filter") for r in rs) / n,
                        "Reranking": sum(st(r, "rerank") for r in rs) / n,
                        "Total": sum(r["ms"] for r in rs) / n})
    return {k: statistics.mean(x[k] for x in per) for k in per[0]} if per else None


fmt = lambda x, f: "-" if x is None else format(x, f)
tsv = [("panel", "bar", "item", "measured", "paper")]
print("Figure 1a: CPU time per query and stage (ms), MS MARCO, index in DRAM, one query per core (paper under each row)")
for bar in ("LEMUR", "Chimera-CPU", "MARS"):
    got, paper = stage_means(bar), PAPER_A[bar]
    keys = list(paper)
    print(f"  {bar:12s}" + "".join(f"{k:>26s}" for k in keys))
    print(f"  {'':12s}" + "".join(f"{fmt(got and got.get(k), '.2f'):>26s}" for k in keys))
    print(f"  {'  paper':12s}" + "".join(f"{paper[k]:>26.2f}" for k in keys))
    tsv += [("a", bar, k, fmt(got and got.get(k), ".4f"), f"{paper[k]:.4f}") for k in keys]

# (b)
pq, pb = by_bar.get("MARS in DRAM: throughput"), by_bar.get("MARS on SSD: bytes per tier")
qps = mb = None
if pq:
    s = pq["plan_row"].split()[0]
    v = [float(r["qps"]) for f in glob.glob(f"{OUT}/{D}/{group(pq)}-r[0-9]*.sum.tsv")
         for r in csv.DictReader(open(f), delimiter="\t") if r["setting"] == s]
    qps = statistics.mean(v) if v else None  # the mean over the repeats, as the paper's
if pb:
    s = pb["plan_row"].split()[0]
    for f in sorted(glob.glob(f"{OUT}/{D}/{group(pb)}-r[0-9]*.out")):
        rs = rows(f, s)
        if rs:
            mb = {t: sum(r["stages"].get(k, {}).get("bytes", 0) for r in rs) / len(rs) / 1e6 for t, k in TIERS}
            break
drives = None
if os.path.exists(f"{OUT}/{D}/drives.json"):
    try:
        drives = json.load(open(f"{OUT}/{D}/drives.json"))["jobs"][0]["read"]["bw_bytes"] / 1e9
    except (KeyError, ValueError, IndexError):
        pass
print("\nFigure 1b: read rate (GB/s) MARS's all-DRAM throughput would need with every tier on SSD (paper under)")
need = {t: (qps * mb[t] / 1e3 if qps and mb else None) for t, _ in TIERS}
pneed = {t: PAPER_B["qps"] * PAPER_B[t] / 1e3 for t, _ in TIERS}
total = sum(need.values()) if all(need.values()) else None
print(f"  {'':12s}{'IVF':>9s}{'Flat':>9s}{'Residual':>10s}{'MARS':>9s}{'Drives':>9s}   all-DRAM QPS, MB per query")
print(f"  {'measured':12s}" + "".join(f"{fmt(need[t], '.1f'):>9s}" for t, _ in TIERS[:2]) + f"{fmt(need['Residual'], '.1f'):>10s}"
      f"{fmt(total, '.1f'):>9s}{fmt(drives, '.1f'):>9s}   {fmt(qps, ',.0f')}, " +
      ", ".join(f"{t} {fmt(mb and mb[t], '.3f')}" for t, _ in TIERS))
print(f"  {'paper':12s}" + "".join(f"{pneed[t]:>9.1f}" for t, _ in TIERS[:2]) + f"{pneed['Residual']:>10.1f}"
      f"{sum(pneed.values()):>9.1f}{PAPER_B['drives']:>9.1f}   {PAPER_B['qps']:,.0f}, " +
      ", ".join(f"{t} {PAPER_B[t]:.3f}" for t, _ in TIERS))
tsv += [("b", "MARS", f"{t} GB/s", fmt(need[t], ".3f"), f"{pneed[t]:.3f}") for t, _ in TIERS]
tsv += [("b", "MARS", "total GB/s", fmt(total, ".3f"), f"{sum(pneed.values()):.3f}"),
        ("b", "Drives", "GB/s", fmt(drives, ".3f"), f"{PAPER_B['drives']:.3f}"),
        ("b", "MARS", "all-DRAM QPS", fmt(qps, ".1f"), f"{PAPER_B['qps']}")]
with open(f"{OUT}/figure1.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/figure1.tsv")
