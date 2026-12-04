#!/usr/bin/env python3
"""Section 7.3's merge profiling from an experiment's results, printed beside the paper's values.
Timing runs (<d>-<arm>-t<rep>): QPS from [RUN], mean query ms and merge ms per query (merge = the merge stage +
the scan's per-token merge, stages.merge.ms + stage1_regroup_work_ms, as Figure 5 draws it), mean over the repeats.
Counter runs (<d>-<arm>-p<set>, every lane; <d>-<arm>-one-p<set>, one lane): the [PMU] line's totals over every
thread, per merge (merges = queries); a merge's counters = the reduction's window + the scan's per-bucket append
window. Set 1: L2 misses, last-level cache misses, L1D read misses; set 2: dTLB walks, loads missing L2 and L3.
Counts in thousands per merge, cycles and instructions in millions.
The section's claims, per corpus: partitioned vs dense L2 and LLC misses (ratio); a query's dense arrays (two 8-byte
values per document, from the reference); the dense merge's cycles with one lane vs every lane; permuted vs
identity-table document IDs (merge ms); one pass vs two (merge ms, L1D misses, QPS).
Writes OUT/merge_profile.tsv (every arm's timing and counters).
    python3 script/py/merge_profile.py OUT          (OUT: the experiment's output directory, $ROOT/results/merge_profile)
"""
import glob, json, os, re, statistics, sys
import reference

OUT = sys.argv[1]
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
ARMS = ("merge", "dense", "part", "part2", "dense-id", "dense-perm")
SLOTS = ("q", "scan", "reduce", "append")
plans = reference.joined("merge_profile", ("dataset",))


def timing(path):  # {queries, qps, ms, merge} of one run
    rows = [json.loads(l) for l in open(path) if l.startswith('{"query"')]
    if not rows:
        return None
    qps = None
    for line in open(path):
        if line.startswith("[RUN]"):
            m = re.search(r"\bqps=([0-9.e+]+)", line)
            qps = float(m.group(1)) if m else qps
    n = len(rows)
    merge = sum(r.get("stages", {}).get("merge", {}).get("ms", 0) + r.get("stage1_regroup_work_ms", 0) for r in rows)
    return {"queries": n, "qps": qps, "ms": sum(r["ms"] for r in rows) / n, "merge": merge / n}


def counters(path):  # per merge: Mcycles, Minstr and the set's three events (k), from the [PMU] line
    if not os.path.exists(path):
        return None
    for line in open(path):
        if line.startswith("[PMU] pass="):
            f = dict(kv.split("=", 1) for kv in line.split()[1:])
            c = {s: [int(x) for x in f[s].split(",")] for s in SLOTS}
            q = c["reduce"][0]
            if not q:
                return None
            m = [c["reduce"][i] + c["append"][i] for i in range(1, 6)]
            return {"merges": q, "mcyc": m[0] / q / 1e6, "minstr": m[1] / q / 1e6,
                    "ev": [m[i] / q / 1e3 for i in (2, 3, 4)]}
    return None


def mean_timing(d, arm):
    t = [x for x in (timing(p) for p in sorted(glob.glob(f"{OUT}/{d}-{arm}-t[0-9]*.out"))) if x]
    if not t:
        return None
    return {k: statistics.mean(x[k] for x in t if x[k] is not None) for k in ("qps", "ms", "merge")} | {"runs": len(t)}


fmt = lambda x, f: "-" if x is None else format(x, f)
ratio = lambda a, b: None if a is None or b in (None, 0) else a / b
tsv = [("dataset", "arm", "runs", "qps", "query_ms", "merge_ms", "set1_mcyc", "l2_miss_k", "llc_miss_k", "l1d_miss_k",
        "set2_mcyc", "dtlb_walk_k", "load_l2_miss_k", "load_l3_miss_k")]
for p in plans:
    d = p["dataset"]
    t = {a: mean_timing(d, a) for a in ARMS}
    c1 = {a: counters(f"{OUT}/{d}-{a}-p1.out") for a in ARMS}
    c1one = {a: counters(f"{OUT}/{d}-{a}-one-p1.out") for a in ("merge", "dense", "part")}
    for a in ARMS + ("merge-one", "dense-one", "part-one"):
        ta = t.get(a)
        s1 = counters(f"{OUT}/{d}-{a}-p1.out")
        s2 = counters(f"{OUT}/{d}-{a}-p2.out")
        if not (ta or s1 or s2):
            continue
        tsv.append((d, a, str(ta["runs"]) if ta else "", fmt(ta and ta["qps"], ".1f"), fmt(ta and ta["ms"], ".2f"),
                    fmt(ta and ta["merge"], ".2f"), fmt(s1 and s1["mcyc"], ".2f"),
                    *(fmt(s1["ev"][i], ".1f") if s1 else "" for i in range(3)), fmt(s2 and s2["mcyc"], ".2f"),
                    *(fmt(s2["ev"][i], ".1f") if s2 else "" for i in range(3))))
    g = lambda dct, a, k: dct[a][k] if dct.get(a) else None
    ev = lambda dct, a, i: dct[a]["ev"][i] if dct.get(a) else None
    rows = [
        ("L2 misses per merge (k), dense / partitioned", ev(c1, "dense", 0), ev(c1, "part", 0),
         float(p["paper_l2_dense_k"]), float(p["paper_l2_part_k"]), ".1f", "x fewer"),
        ("LLC misses per merge (k), dense / partitioned", ev(c1, "dense", 1), ev(c1, "part", 1),
         float(p["paper_llc_dense_k"]), float(p["paper_llc_part_k"]), ".1f", "x fewer"),
        ("dense merge Mcycles, every lane / one lane", g(c1, "dense", "mcyc"), g(c1one, "dense", "mcyc"),
         float(p["paper_dense_mcyc"]), float(p["paper_dense_one_mcyc"]), ".2f", "x the cycles"),
        ("dense merge ms, permuted / identity table", g(t, "dense-perm", "merge"), g(t, "dense-id", "merge"),
         float(p["paper_merge_ms_dense_perm"]), float(p["paper_merge_ms_dense_id"]), ".2f", "pct longer"),
        ("partitioned merge ms, two passes / one", g(t, "part2", "merge"), g(t, "part", "merge"),
         float(p["paper_merge_ms_part2"]), float(p["paper_merge_ms_part"]), ".2f", "pct shorter in one"),
        ("partitioned L1D misses (k), two passes / one", ev(c1, "part2", 2), ev(c1, "part", 2),
         float(p["paper_l1d_part2_k"]), float(p["paper_l1d_part_k"]), ".1f", "x fewer in one"),
        ("partitioned QPS, one pass / two", g(t, "part", "qps"), g(t, "part2", "qps"),
         float(p["paper_qps_part"]), float(p["paper_qps_part2"]), ".0f", "pct more"),
    ]
    print(f"{NAMES[d]} ({p['plan_row'].split()[0]}; a query's dense arrays: {p['paper_dense_mb']} MB per lane)")
    print(f"  {'':48s}{'measured':>22s}{'ratio':>9s}{'paper':>22s}{'ratio':>9s}")
    for label, a, b, pa, pb, f, kind in rows:
        r, pr = ratio(a, b), pa / pb
        conv = (lambda x: None if x is None else (x - 1) * 100) if "pct" in kind and "shorter" not in kind else \
               (lambda x: None if x is None else (1 - 1 / x) * 100) if "shorter" in kind else (lambda x: x)
        rf = ".0f" if "pct" in kind else ".1f"
        print(f"  {label:48s}{fmt(a, f) + ' / ' + fmt(b, f):>22s}{fmt(conv(r), rf):>9s}"
              f"{format(pa, f) + ' / ' + format(pb, f):>22s}{format(conv(pr), rf):>9s}  {kind}")
    print()
with open(f"{OUT}/merge_profile.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"wrote {OUT}/merge_profile.tsv")
