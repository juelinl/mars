#!/usr/bin/env python3
"""Figure 8 (Section 7.8) from an experiment's results, printed beside the paper's values; drawn to OUT/figure8.pdf when
matplotlib is installed. OUT/figure8.tsv holds every point.
  drives  all-SSD throughput at Recall@100 0.99 (QPS, median over the repeats) over the first 1-6 drives, and its
          speedup over one drive (the paper's left panel)
  load    all-SSD p99 latency (ms) at the 0.95 setting: open loop at 50% and 80% of capacity (from arrival, over the
          arrivals inside the measurement window; each run's percentile at position round(p x (n - 1))) and the closed
          loop, 48 queries in flight (each run's percentile at position floor(p x n)); median over the runs (middle panel)
  cores   mean per-query latency (ms; the mean over a run's queries, averaged over the repeats) by cores per query, one
          query at a time, every tier in DRAM (right panel)
    python3 script/py/figure8.py OUT          (OUT: the experiment's output directory, $ROOT/results/figure8)
"""
import csv, glob, json, os, statistics, sys
import reference

OUT = sys.argv[1]
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
plans = reference.joined("figure8", ("dataset", "part", "n"))
setting = lambda p: p["plan_row"].split()[0]


def runs(p, ext):
    return sorted(glob.glob(f"{OUT}/{p['dataset']}/{p['part']}-{p['n']}-r[0-9]*.{ext}"))


def rows(path, s):
    return [r for r in (json.loads(l) for l in open(path) if l.startswith('{"query"')) if r.get("config") == s]


def qps(p):  # median QPS over the repeats of one drives cell
    v = [float(r["qps"]) for f in runs(p, "sum.tsv") for r in csv.DictReader(open(f), delimiter="\t")
         if r["setting"] == setting(p)]
    return statistics.median(v) if v else None


def p99(p):  # median over the runs of each run's p99 (ms)
    vals = []
    for f in runs(p, "out"):
        rs = rows(f, setting(p))
        if p["n"] == "100":  # closed loop
            lat = sorted(r["latency_ms"] for r in rs)
            if lat:
                vals.append(lat[min(len(lat) - 1, int(0.99 * len(lat)))])
        else:  # open loop: arrivals inside the window that started before the drain deadline
            lat = sorted(r["latency_ms"] for r in rs if r.get("in_window") and not r.get("censored"))
            if lat:
                vals.append(lat[min(len(lat) - 1, int(round(0.99 * (len(lat) - 1))))])
            if any(r.get("in_window") and r.get("censored") for r in rs):
                print(f"note: {NAMES[p['dataset']]} {p['n']}% load: censored arrivals in {os.path.basename(f)} "
                      "(the system could not keep up)")
    return statistics.median(vals) if vals else None


def mean_ms(p):  # per-query ms, mean per run, averaged over the repeats
    per = []
    for f in runs(p, "out"):
        ms = [r["ms"] for r in rows(f, setting(p))]
        if ms:
            per.append(sum(ms) / len(ms))
    return statistics.mean(per) if per else None


fmt = lambda x, f: "-" if x is None else format(x, f)
tsv = [("dataset", "part", "config", "n", "value", "paper_value")]
got = {}
for p in plans:
    v = {"drives": qps, "load": p99, "cores": mean_ms}[p["part"]](p)
    got[(p["dataset"], p["part"], int(p["n"]))] = (v, float(p["paper_value"]))
    tsv.append((p["dataset"], p["part"], p["config"], p["n"], fmt(v, ".4f" if p["part"] == "cores" else ".2f"),
                p["paper_value"]))
series = lambda d, part: sorted((k[2], v) for k, v in got.items() if k[:2] == (d, part))

print("Figure 8, left: all-SSD throughput (QPS) by drive count at Recall@100 >= 0.99 (paper under each row); "
      "last column: six drives over one")
for d in NAMES:
    s = series(d, "drives")
    if not s:
        continue
    rel = lambda i: s[-1][1][i] / s[0][1][i] if s[-1][1][i] and s[0][1][i] else None
    print(f"  {NAMES[d]:12s}" + "".join(f"{str(n) + ' drv':>9s}" for n, _ in s))
    print(f"  {'':12s}" + "".join(f"{fmt(v[0], ',.0f'):>9s}" for _, v in s) + f"{fmt(rel(0), '.1f') + 'x':>8s}")
    print(f"  {'  paper':12s}" + "".join(f"{v[1]:>9,.0f}" for _, v in s) + f"{fmt(rel(1), '.1f') + 'x':>8s}")
print("\nFigure 8, middle: all-SSD p99 latency (ms) by load at Recall@100 >= 0.95; Full = 48 queries in flight "
      "(paper under each row)")
for d in NAMES:
    s = series(d, "load")
    if not s:
        continue
    print(f"  {NAMES[d]:12s}" + "".join(f"{('Full' if n == 100 else str(n) + '%'):>9s}" for n, _ in s))
    print(f"  {'':12s}" + "".join(f"{fmt(v[0], '.1f'):>9s}" for _, v in s))
    print(f"  {'  paper':12s}" + "".join(f"{v[1]:>9.1f}" for _, v in s))
print("\nFigure 8, right: mean latency (ms) by cores per query, one query at a time, all tiers in DRAM (paper under "
      "each row)")
for d in NAMES:
    s = series(d, "cores")
    if not s:
        continue
    print(f"  {NAMES[d]:12s}" + "".join(f"{str(n) + ' c':>9s}" for n, _ in s))
    print(f"  {'':12s}" + "".join(f"{fmt(v[0], '.2f'):>9s}" for _, v in s))
    print(f"  {'  paper':12s}" + "".join(f"{v[1]:>9.2f}" for _, v in s))
with open(f"{OUT}/figure8.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    marks = {"lotte": "o", "hotpot": "s", "msmarco": "^"}
    for ax, (part, xl, yl, title) in zip(axes, (("drives", "SSDs", "speedup over one SSD", "All-SSD scaling"),
                                                ("load", "load (%; 100 = full)", "p99 (ms)", "All-SSD p99"),
                                                ("cores", "cores per query", "ms per query", "All-DRAM latency"))):
        for d in NAMES:
            pts = [(n, v[0]) for n, v in series(d, part) if v[0]]
            if part == "drives" and pts:
                pts = [(n, v / pts[0][1]) for n, v in pts]
            if pts:
                ax.plot(*zip(*pts), marker=marks[d], label=NAMES[d])
        if part == "drives":
            ax.plot([1, 6], [1, 6], ":", color="0.5", label="linear")
        if part == "cores":
            ax.set_xscale("log", base=2)
        ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_title(title)
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/figure8.pdf")
    print(f"\nwrote {OUT}/figure8.tsv and {OUT}/figure8.pdf")
except ImportError:
    print(f"\nwrote {OUT}/figure8.tsv (matplotlib not installed: no figure)")
