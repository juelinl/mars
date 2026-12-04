#!/usr/bin/env python3
"""Figure 4 from an experiment's results: each point's throughput (median over the repeats) and recall beside the
paper's, summarized per corpus and system, and the figure itself (OUT/figure4.pdf, when matplotlib is installed):
each system's Pareto front per corpus and metric, the measured curves solid and the paper's dashed. OUT/figure4.tsv
holds every point.
    python3 script/py/figure4.py OUT          (OUT: the experiment's output directory, $ROOT/results/figure4)
"""
import csv, glob, statistics, sys
import reference

OUT = sys.argv[1]
DATASETS = (("lotte", "LoTTE"), ("hotpot", "HotpotQA"), ("msmarco", "MS MARCO"))
METRICS = (("R@10", "r10", 0.85, "Recall@10", 0.05), ("R@100", "r100", 0.85, "Recall@100", 0.05))
# (series, color, marker), the paper's styles
SERIES = (("MARS all-DRAM", "#4a0505", "o"), ("MARS hybrid", "#c0392b", "o"), ("MARS all-SSD", "#f08a6c", "o"),
          ("LEMUR", "#0072B2", "s"), ("EMVB", "#56B4E9", "P"), ("GEM", "#009E73", "^"), ("IGP", "#7B3294", "D"),
          ("PLAID", "#E69F00", "v"))

plans = reference.joined("figure4", ("dataset", "series", "config", "setting"))
group = lambda p: f"{p['system']}-{p['config'].replace('/', '_')}"
measured = {}  # (dataset, group, setting) -> [(qps, R@10, R@100)] over the repeats
for p in {(p["dataset"], group(p)) for p in plans}:
    for f in sorted(glob.glob(f"{OUT}/{p[0]}/{p[1]}-r[0-9]*.sum.tsv")):
        for r in csv.DictReader(open(f), delimiter="\t"):
            measured.setdefault((p[0], p[1], r["setting"]), []).append(
                (float(r["qps"]), float(r["R@10"]), float(r["R@100"])))
for p in plans:
    reps = measured.get((p["dataset"], group(p), p["plan_row"].split()[0]), [])
    p["n"] = len(reps)
    p["qps"] = statistics.median(x[0] for x in reps) if reps else None
    p["r10"] = statistics.mean(x[1] for x in reps) if reps else None
    p["r100"] = statistics.mean(x[2] for x in reps) if reps else None

print("Figure 4: each plotted point's throughput (median over the repeats) against the paper's, and recall")
print(f"{'corpus':9s}{'system':15s}{'points':>9s}{'qps measured/paper':>27s}{'max |dR@10|':>13s}{'max |dR@100|':>14s}")
for d, name in DATASETS:
    for s, _, _ in SERIES:
        ps = [p for p in plans if p["dataset"] == d and p["series"] == s]
        got = [p for p in ps if p["qps"] is not None]
        if not ps:
            continue
        if not got:
            print(f"{name:9s}{s:15s}{0:>4d} / {len(ps):<3d}")
            continue
        ratio = [p["qps"] / float(p["paper_qps"]) for p in got]
        dr10 = max(abs(p["r10"] - float(p["paper_r10"])) for p in got)
        dr100 = max(abs(p["r100"] - float(p["paper_r100"])) for p in got)
        print(f"{name:9s}{s:15s}{len(got):>4d} / {len(ps):<3d}"
              f"{statistics.median(ratio):>12.2f}x  ({min(ratio):.2f}-{max(ratio):.2f}x){dr10:>13.4f}{dr100:>14.4f}")
with open(f"{OUT}/figure4.tsv", "w") as f:
    f.write("dataset\tseries\tconfig\tsetting\trepeats\tqps\tR@10\tR@100\tpaper_qps\tpaper_R@10\tpaper_R@100\n")
    for p in plans:
        v = lambda k, fmt: "" if p[k] is None else format(p[k], fmt)
        f.write("\t".join([p["dataset"], p["series"], p["config"], p["plan_row"].split()[0], str(p["n"]),
                           v("qps", ".1f"), v("r10", ".4f"), v("r100", ".4f"), p["paper_qps"], p["paper_r10"],
                           p["paper_r100"]]) + "\n")


def front(points, lo, mars):  # the fastest point at each recall; MARS thinned to one point per 0.01 of recall
    out, best = [], -1.0
    for q, r in sorted(points, key=lambda x: (-x[0], -x[1])):
        if r > best:
            out.append((q, r))
            best = r
    out = [x for x in sorted(out, key=lambda x: x[1]) if x[1] >= lo]
    if mars:  # as the paper: the fastest point just passing each 0.01 (Recall@10: also each 0.005 from 0.95)
        steps = [round(lo + 0.01 * i, 2) for i in range(int(round((0.99 - lo) / 0.01)) + 1)] + [0.995, 0.998]
        if key == "r10":
            steps = sorted(set(steps) | {round(0.95 + 0.005 * i, 3) for i in range(10)})
        out = sorted({max((x for x in out if x[1] >= t), default=None) for t in steps} - {None}, key=lambda x: x[1])
    return out


try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker
except ImportError:
    print(f"\nwrote {OUT}/figure4.tsv (matplotlib not installed: no figure)")
    sys.exit(0)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.linewidth": 0.6})
fig, axes = plt.subplots(1, 6, figsize=(7.0, 1.75), sharey=True)
for k, ((d, name), (metric, key, lo, mname, step)) in enumerate([(x, m) for x in DATASETS for m in METRICS]):
    ax = axes[k]
    for s, color, marker in SERIES:
        ps = [p for p in plans if p["dataset"] == d and p["series"] == s and float(p["paper_r100"]) > 0.1001]
        mars = s.startswith("MARS")
        paper = front([(float(p["paper_qps"]), float(p[f"paper_{key}"])) for p in ps], lo, mars)
        meas = front([(p["qps"], p[key]) for p in ps if p["qps"] is not None and p["r100"] > 0.1001], lo, mars)
        if paper:
            ax.plot([r for _, r in paper], [q for q, _ in paper], ls="--", lw=0.6, color=color, alpha=0.45)
        if meas:
            ax.plot([r for _, r in meas], [q for q, _ in meas], ls="-", lw=0.8, color=color, marker=marker,
                    ms=2.4 if marker == "h" else 1.9, markerfacecolor="white" if marker == "h" else color,
                    markeredgewidth=0.7, label=s)
    ax.set_yscale("log")
    ax.set_xlim(lo, 1.0)
    ax.xaxis.set_major_locator(ticker.MultipleLocator(step))
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f" if step < 0.1 else "%.1f"))
    ax.set_xlabel(mname, labelpad=1)
    ax.set_title(name, fontsize=7, pad=2)
    ax.tick_params(labelsize=6.5, pad=1.5)
    ax.grid(True, which="major", lw=0.3, alpha=0.5)
axes[0].set_ylabel("QPS", labelpad=0.5)
handles, labels = [], []
for ax in axes:
    for h, l in zip(*ax.get_legend_handles_labels()):
        if l not in labels:
            handles.append(h)
            labels.append(l)
handles.append(plt.Line2D([], [], ls="--", lw=0.6, color="#555555", alpha=0.6))
labels.append("the paper's curves")
fig.legend(handles, labels, loc="upper center", ncol=8, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, 1.08),
           handlelength=1.5, columnspacing=0.8)
fig.tight_layout(w_pad=0.3)
fig.savefig(f"{OUT}/figure4.pdf", bbox_inches="tight")
print(f"\nwrote {OUT}/figure4.tsv and {OUT}/figure4.pdf")
