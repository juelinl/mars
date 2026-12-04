#!/usr/bin/env python3
"""Figure 6 (Section 7.5) from an experiment's results, printed beside the paper's values; drawn to OUT/figure6.pdf when
matplotlib is installed. OUT/figure6.tsv holds every point.
  drives  hybrid throughput at Recall@100 0.99 (QPS, median over the repeats) over the first 1-6 drives for v4 (fixed
          shortlist, full eight-bit residuals) and v6 (MARS), MARS's speedup over v4 per drive count, and the first
          drive count where MARS reaches 95% of its six-drive throughput (the figure's shading)
  dram    v6's setting with every tier in DRAM (median QPS): the figure's dash-dotted line
    python3 script/py/figure6.py OUT          (OUT: the experiment's output directory, $ROOT/results/figure6)
"""
import csv, glob, statistics, sys
import reference

OUT = sys.argv[1]
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
plans = reference.joined("figure6", ("dataset", "part", "arm", "n"))


def qps(p):  # median QPS over the repeats of one cell
    name = f"drives-{p['arm']}-{p['n']}" if p["part"] == "drives" else f"dram-{p['arm']}"
    s = p["plan_row"].split()[0]
    v = [float(r["qps"]) for f in glob.glob(f"{OUT}/{p['dataset']}/{name}-r[0-9]*.sum.tsv")
         for r in csv.DictReader(open(f), delimiter="\t") if r["setting"] == s]
    return statistics.median(v) if v else None


fmt = lambda x, f: "-" if x is None else format(x, f)
tsv = [("dataset", "part", "arm", "n", "qps", "paper_qps")]
got = {}
for p in plans:
    v = qps(p)
    got[(p["dataset"], p["part"], p["arm"], int(p["n"]))] = (v, float(p["paper_qps"]))
    tsv.append((p["dataset"], p["part"], p["arm"], p["n"], fmt(v, ".1f"), p["paper_qps"]))


def knee(series, i):  # first drive count reaching 95% of six drives' throughput
    six = dict(series).get(6, (None, None))[i]
    return next((n for n, v in series if v[i] is not None and six and v[i] >= 0.95 * six), None)


print("Figure 6: hybrid throughput (QPS) by drive count at Recall@100 >= 0.99 (paper under each row); MARS / fixed = "
      "MARS's speedup over the fixed shortlist")
for d in NAMES:
    s4 = sorted((k[3], v) for k, v in got.items() if k[:3] == (d, "drives", "v4"))
    s6 = sorted((k[3], v) for k, v in got.items() if k[:3] == (d, "drives", "v6"))
    if not s6:
        continue
    dram = got.get((d, "dram", "v6", 6), (None, None))
    print(f"  {NAMES[d]:22s}" + "".join(f"{str(n) + ' drv':>9s}" for n, _ in s6) + f"{'all-DRAM':>10s}")
    for i, tag in ((0, ""), (1, "  paper")):
        print(f"  {(tag or 'fixed shortlist'):22s}" + "".join(f"{fmt(v[i], ',.0f'):>9s}" for _, v in s4))
        print(f"  {(tag or 'MARS'):22s}" + "".join(f"{fmt(v[i], ',.0f'):>9s}" for _, v in s6) + f"{fmt(dram[i], ',.0f'):>10s}")
        ratio = [v6[i] / v4[i] if v6[i] and v4[i] else None for (_, v6), (_, v4) in zip(s6, s4)]
        print(f"  {(tag + ' ' if tag else '') + 'MARS / fixed':22s}" + "".join(f"{fmt(r, '.2f') + 'x':>9s}" for r in ratio))
    print(f"  {'':22s}MARS within 5% of six drives from {fmt(knee(s6, 0), 'd')} drives (paper: {fmt(knee(s6, 1), 'd')})")
with open(f"{OUT}/figure6.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    for ax, d in zip(axes, NAMES):
        for arm, ls, label in (("v6", "-o", "MARS"), ("v4", "--o", "fixed shortlist")):
            pts = sorted((k[3], v[0]) for k, v in got.items() if k[:3] == (d, "drives", arm) and v[0])
            if pts:
                ax.plot(*zip(*pts), ls, label=label, mfc="white" if arm == "v4" else None)
        dram = got.get((d, "dram", "v6", 6), (None,))[0]
        if dram:
            ax.axhline(dram, ls="-.", color="0.4", label="all-DRAM MARS")
        ax.set_xlabel("drives"); ax.set_ylabel("QPS"); ax.set_title(NAMES[d])
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/figure6.pdf")
    print(f"\nwrote {OUT}/figure6.tsv and {OUT}/figure6.pdf")
except ImportError:
    print(f"\nwrote {OUT}/figure6.tsv (matplotlib not installed: no figure)")
