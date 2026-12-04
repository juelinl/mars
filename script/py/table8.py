#!/usr/bin/env python3
"""Table 8 and Section 7.10 from an experiment's results, printed beside the paper's values:
  sizes (GiB, from the planes index's manifest; SSD padding included): router = the int8 router and the RaBitQ router
      (tiers router_leaves, router); filter = the IVF leaves, the flat records and the IVF lookup (ivf, flat,
      ivf_lookup); rerank = the two residual planes (residual_hi, residual_lo); total = router + filter + rerank,
      as Table 8 prints it (documents.bin, a few MB per corpus and 0.5 GiB on MS MARCO v2, is not counted);
  build: mars_build --onepass's wall time (s) and peak resident memory (GiB); planes: mars_bundle planes's.
Writes OUT/table8.tsv.
    python3 script/py/table8.py OUT          (OUT: the experiment's output directory, $ROOT/results/table8)
"""
import json, os, sys
import reference

OUT = sys.argv[1]
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO", "wiki": "Wikipedia", "msmarco2": "MS MARCO v2"}
COLS = (("router_gib", "Router GiB", ".2f"), ("filter_gib", "Filter GiB", ".1f"), ("rerank_gib", "Rerank GiB", ".1f"),
        ("total_gib", "Total GiB", ".1f"), ("build_s", "Build s", ".1f"), ("build_gib", "Build GiB", ".1f"),
        ("planes_s", "Planes s", ".1f"), ("planes_gib", "Planes GiB", ".2f"),
        ("time_s", "Time s", ".0f"), ("memory_gib", "Memory GiB", ".1f"))  # Table 8's construction columns
GIB = 2 ** 30
plans = reference.values("table8")  # the paper's values, one row per corpus


def measured(d):
    got = {}
    path = f"{OUT}/{d}-planes.manifest.json"
    if os.path.exists(path):
        m = json.load(open(path))
        files, tiers = m["files"], m["tiers"]
        tier = lambda names: {p for t in names if t in tiers for p in tiers[t]["layouts"].values()}
        size = lambda paths: sum(int(files[p]["bytes"]) for p in paths) / GIB
        got["router_gib"] = size(tier(("router_leaves", "router")))
        got["filter_gib"] = size(tier(("ivf", "flat", "ivf_lookup")))
        got["rerank_gib"] = size(tier(("residual_hi", "residual_lo")))
        got["total_gib"] = got["router_gib"] + got["filter_gib"] + got["rerank_gib"]  # as Table 8: the three columns' sum
    for step in ("build", "planes"):  # GNU time: wall seconds, peak RSS in KiB
        path = f"{OUT}/{d}.{step}.time"
        if os.path.exists(path):
            secs, kib = open(path).read().split()[-2:]
            got[f"{step}_s"], got[f"{step}_gib"] = float(secs), int(kib) / 2 ** 20
    if "build_s" in got and "planes_s" in got:  # Table 8 prints the end-to-end time and the larger peak
        got["time_s"], got["memory_gib"] = got["build_s"] + got["planes_s"], max(got["build_gib"], got["planes_gib"])
    return got


print("Table 8 and Section 7.10: index size on disk and build cost (paper under each row)")
print(f"{'':14s}" + "".join(f"{label:>12s}" for _, label, _ in COLS))
tsv = [("dataset",) + tuple(f"{c}{s}" for c, _, _ in COLS for s in ("", "_paper"))]
for p in plans:
    d = p["dataset"]
    got = measured(d)
    p["time_s"], p["memory_gib"] = str(float(p["build_s"]) + float(p["planes_s"])), str(max(float(p["build_gib"]), float(p["planes_gib"])))
    print(f"  {NAMES[d]:12s}" + "".join(f"{format(got[c], f) if c in got else '-':>12s}" for c, _, f in COLS))
    print(f"  {'  paper':12s}" + "".join(f"{format(float(p[c]), f):>12s}" for c, _, f in COLS))
    tsv.append((d,) + tuple(v for c, _, f in COLS for v in (format(got[c], f) if c in got else "", p[c])))
with open(f"{OUT}/table8.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/table8.tsv")
