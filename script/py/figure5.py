#!/usr/bin/env python3
"""Figure 5 from an experiment's results, printed beside the paper's values: per corpus and bar (kernel x reduction),
the mean query time (ms; the per-query ms field, mean over a run's queries, then over the repeats), the time merging
token matches into document scores (the hatched part: the merge stage + the scan's per-token merge,
stages.merge.ms + stage1_regroup_work_ms), and the throughput (mean over the repeats), with the speedup over
AVX-512 with dense arrays (Chimera-CPU's execution). Then Section 7.3's derived numbers: AMX + partitioned over
Chimera-CPU, the merge's share of query time with dense arrays, and VNNI's throughput relative to AMX.
Writes OUT/figure5.tsv; draws OUT/figure5.pdf when matplotlib is installed.
    python3 script/py/figure5.py OUT          (OUT: the experiment's output directory, $ROOT/results/figure5)
"""
import csv, glob, json, os, statistics, sys
import reference

OUT = sys.argv[1]
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
KERNELS = (("avx", "AVX-512"), ("vnni", "VNNI"), ("amx", "AMX"))
REDUCTIONS = (("merge", "merge"), ("dense", "dense"), ("part", "partitioned"))
plans = reference.joined("figure5", ("dataset", "arm"))


def run(path, setting):  # (query ms, merge ms, qps, min R@100) of one run
    rows = [json.loads(l) for l in open(path) if l.startswith('{"query"')]
    rows = [r for r in rows if r.get("config") == setting]
    if not rows:
        return None
    n = len(rows)
    ms = sum(r["ms"] for r in rows) / n
    merge = sum(r["stages"].get("merge", {}).get("ms", 0.0) + r.get("stage1_regroup_work_ms", 0.0) for r in rows) / n
    qps = rec = None
    s = path[:-len(".out")] + ".sum.tsv"
    if os.path.exists(s):
        for r in csv.DictReader(open(s), delimiter="\t"):
            if r["setting"] == setting:
                qps, rec = float(r["qps"]), float(r["R@100"])
    return ms, merge, qps, rec


cells = {}
for p in plans:
    name = p["plan_row"].split()[0]
    rs = [x for x in (run(f, name) for f in sorted(glob.glob(f"{OUT}/{p['dataset']}-{p['arm']}-r[0-9]*.out"))) if x]
    mean = lambda i: statistics.mean(x[i] for x in rs if x[i] is not None) if any(x[i] is not None for x in rs) else None
    cells[(p["dataset"], p["arm"])] = {"plan": p, "runs": len(rs), "ms": mean(0), "merge": mean(1), "qps": mean(2),
                                       "recall": min((x[3] for x in rs if x[3] is not None), default=None)}

fmt = lambda x, f: "-" if x is None else format(x, f)
tsv = [("dataset", "arm", "runs", "query_ms", "merge_ms", "qps", "min_R@100", "paper_query_ms", "paper_merge_ms",
        "paper_qps")]
print("Figure 5: all-DRAM query time (ms) at Recall@100 >= 0.95, one query per core; merge time in parentheses; "
      "speedup over AVX-512 + dense (paper under each row)")
for d in NAMES:
    if not any(k[0] == d for k in cells):
        continue
    print(f"{NAMES[d]}")
    print(f"  {'':12s}" + "".join(f"{label:>26s}" for _, label in REDUCTIONS))
    base = cells.get((d, "avx-dense"))
    for k, klabel in KERNELS:
        got, paper = [], []
        for r, _ in REDUCTIONS:
            c = cells.get((d, f"{k}-{r}"))
            if c is None:
                got.append("-"); paper.append("-"); continue
            p = c["plan"]
            sp = c["qps"] / base["qps"] if c["qps"] and base and base["qps"] else None
            psp = float(p["paper_qps"]) / float(base["plan"]["paper_qps"])
            got.append(f"{fmt(c['ms'], '.1f')} ({fmt(c['merge'], '.1f')}) {fmt(sp, '.2f')}x")
            paper.append(f"{float(p['paper_query_ms']):.1f} ({float(p['paper_merge_ms']):.1f}) {psp:.2f}x")
            tsv.append((d, f"{k}-{r}", str(c["runs"]), fmt(c["ms"], ".4f"), fmt(c["merge"], ".4f"), fmt(c["qps"], ".1f"),
                        fmt(c["recall"], ".4f"), p["paper_query_ms"], p["paper_merge_ms"], p["paper_qps"]))
        print(f"  {klabel:12s}" + "".join(f"{g:>26s}" for g in got))
        print(f"  {'  paper':12s}" + "".join(f"{g:>26s}" for g in paper))


def derived(src):  # Section 7.3's numbers from (query ms, merge ms, qps) per (dataset, arm)
    out = {}
    for d in NAMES:
        try:
            v = {a: src(d, a) for a in ("avx-dense", "amx-dense", "vnni-dense", "amx-part", "vnni-part")}
            out[d] = (v["amx-part"][2] / v["avx-dense"][2], 100 * v["avx-dense"][1] / v["avx-dense"][0],
                      100 * v["amx-dense"][1] / v["amx-dense"][0], 100 * v["vnni-dense"][2] / v["amx-dense"][2],
                      100 * v["vnni-part"][2] / v["amx-part"][2])
        except (KeyError, TypeError, ZeroDivisionError):
            out[d] = None
    return out


got = derived(lambda d, a: (cells[(d, a)]["ms"], cells[(d, a)]["merge"], cells[(d, a)]["qps"]))
paper = derived(lambda d, a: tuple(float(cells[(d, a)]["plan"][k]) for k in ("paper_query_ms", "paper_merge_ms", "paper_qps")))
print("\nSection 7.3: AMX + partitioned over Chimera-CPU (x QPS); merge share with dense arrays, AVX-512 / AMX (%); "
      "VNNI / AMX QPS with dense / partitioned (%)")
for d in NAMES:
    for label, v in (("", got.get(d)), ("  paper", paper.get(d))):
        print(f"  {(NAMES[d] if not label else label):12s}" +
              ("-" if v is None else f"{v[0]:.2f}x   {v[1]:.0f} / {v[2]:.0f}%   {v[3]:.0f} / {v[4]:.0f}%"))
for (d, a), c in cells.items():
    if c["recall"] is not None and c["recall"] < 0.95:
        print(f"note: {d} {a} reached Recall@100 {c['recall']:.4f} in some repeat")
with open(f"{OUT}/figure5.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    colors = {"merge": "#bbbbbb", "dense": "#666666", "part": "#d62728"}
    for ax, d in zip(axes, NAMES):
        x = 0
        for k, klabel in KERNELS:
            for r, rlabel in REDUCTIONS:
                c = cells.get((d, f"{k}-{r}"))
                if c and c["ms"]:
                    ax.bar(x, c["ms"], color=colors[r], label=rlabel if k == "avx" else None)
                    ax.bar(x, c["merge"], color="none", hatch="///", edgecolor="black", linewidth=0)
                x += 1
            x += 0.6
        ax.set_title(NAMES[d]); ax.set_xticks([1, 4.6, 8.2]); ax.set_xticklabels([l for _, l in KERNELS])
        ax.set_ylabel("ms per query")
    axes[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{OUT}/figure5.pdf")
    print(f"\nwrote {OUT}/figure5.tsv and {OUT}/figure5.pdf")
except ImportError:
    print(f"\nwrote {OUT}/figure5.tsv (matplotlib not installed: no figure)")
