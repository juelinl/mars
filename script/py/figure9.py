#!/usr/bin/env python3
"""Figure 9 and Section 7.9 (the larger corpora, Wikipedia and MS MARCO v2) from an experiment's results, printed beside
the paper's values: per bar, the throughput at Recall@100 >= 0.95 (QPS, median over the repeats; PLAID: its best repeat) and the peak DRAM
(GiB, the largest peak PSS over the repeats of the setting alone; PLAID: its separate memory run), with all-SSD MARS's speedup over all-SSD Chimera-CPU
and every MARS placement's over PLAID, as the section reports them. Results: OUT/<dataset>/<system>-<placement>-r<k>
(.sum.tsv for throughput, .mem.json for memory; PLAID's memory: <system>-<placement>-mem.mem.json), from script/sh/figure9.sh. Writes OUT/figure9.tsv.
    python3 script/py/figure9.py OUT          (OUT: the experiment's output directory, $ROOT/results/figure9)
"""
import csv, glob, json, statistics, sys
import reference

OUT = sys.argv[1]
NAMES = {"wiki": "Wikipedia", "msmarco2": "MS MARCO v2"}
LABEL = {("mars", "hybrid"): "MARS hybrid", ("mars", "ssd"): "MARS all-SSD", ("chimera", "ssd"): "Chimera-CPU all-SSD",
         ("plaid", "dram"): "PLAID (in DRAM)", ("plaid", "ssd"): "PLAID (mmap, SSD)"}
plans = reference.joined("figure9", ("dataset", "system", "placement"))
num = lambda x: None if x in ("", "pending") else float(x)


def measured(p):
    base = f"{OUT}/{p['dataset']}/{p['system']}-{p['placement']}"
    s = p["plan_row"].split()[0]
    q = [float(r["qps"]) for f in glob.glob(f"{base}-r[0-9]*.sum.tsv") for r in csv.DictReader(open(f), delimiter="\t")
         if r["setting"] == s]
    rec = [float(r["R@100"]) for f in glob.glob(f"{base}-r[0-9]*.sum.tsv") for r in csv.DictReader(open(f), delimiter="\t")
           if r["setting"] == s]
    # memory: the repeats' samplers, and PLAID's separate run under the sampler (<base>-mem; its repeats run without)
    g = [json.load(open(f))["pss_total_gib"] for f in glob.glob(f"{base}-r[0-9]*.mem.json") + glob.glob(f"{base}-mem.mem.json")]
    # PLAID: its best run (the paper takes PLAID's max over the repeats, its run-to-run noise being large); the rest: median
    best = max if p["system"] == "plaid" else statistics.median
    return (best(q) if q else None, max(g) if g else None, min(rec) if rec else None)


fmt = lambda x, f: "-" if x is None else format(x, f)
gfmt = lambda g: fmt(g, ".0f" if g is not None and g >= 10 else ".1f")
tsv = [("dataset", "system", "placement", "setting", "qps", "gib", "min_R@100", "paper_qps", "paper_gib")]
print("Figure 9 and Section 7.9: throughput (QPS) and peak DRAM (GiB) at Recall@100 >= 0.95 (paper beside each value)")
for d in NAMES:
    rows = [p for p in plans if p["dataset"] == d]
    got = {(p["system"], p["placement"]): measured(p) for p in rows}
    print(f"  {NAMES[d]}")
    for p in rows:
        k = (p["system"], p["placement"]); q, g, rec = got[k]
        print(f"    {LABEL[k]:22s}{fmt(q, ',.1f'):>10s} QPS (paper {fmt(num(p['paper_qps']), ',.1f')}){gfmt(g):>8s} GiB "
              f"(paper {gfmt(num(p['paper_gib']))})" + ("" if rec is None or rec >= 0.95 else f"  note: Recall@100 {rec:.4f}"))
        tsv.append((d, *k, p["plan_row"].split()[0], fmt(q, ".1f"), fmt(g, ".2f"), fmt(rec, ".4f"), p["paper_qps"], p["paper_gib"]))
    plaid = next((p for p in rows if p["system"] == "plaid"), None)
    for tag, i in (("measured", 0), ("paper", 1)):
        val = lambda k: (got[k][0] if i == 0 else num(next(p for p in rows if (p["system"], p["placement"]) == k)["paper_qps"]))
        ssd, chim = val(("mars", "ssd")), val(("chimera", "ssd"))
        pk = (plaid["system"], plaid["placement"]) if plaid else None
        pl = val(pk) if pk else None
        parts = [f"all-SSD MARS / Chimera-CPU {fmt(ssd / chim if ssd and chim else None, '.1f')}x"]
        for k in (("mars", "ssd"), ("mars", "hybrid")):
            v = val(k)
            parts.append(f"{LABEL[k]} / PLAID {fmt(v / pl if v and pl else None, ',.0f')}x")
        print(f"    {tag + ':':10s}" + "; ".join(parts))
with open(f"{OUT}/figure9.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/figure9.tsv")
