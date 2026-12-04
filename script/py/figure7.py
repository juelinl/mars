#!/usr/bin/env python3
"""Figure 7 from an experiment's results (py/em25.py's <d>/em25-kr.txt and em25-cov.txt), beside the paper's values
(reference/figure7.tsv): per corpus, decision (one-bit shortlisting; low-bit reads) and error model (shared winners,
independent, fully correlated; shortlisting also the fixed-length shortlist):
  (a, b) coverage (%) at a nominal 99% on set 2, overall and per quartile of winner sharing (the figure plots
         100 - coverage, the miss rate, with the quartiles' range as ticks)
  (c, d) work at the strictest matched-recall target: candidates shortlisted (shortlisting) or documents reading their
         low bits (low-bit reads) per query, as a share of the base (the fixed-length shortlist; the deployed
         shortlist), and shared winners' saving over the independent model
Writes OUT/figure7.tsv in the paper's data-file format (errmodel-em25.tsv).
    python3 script/py/figure7.py OUT          (OUT: the experiment's output directory, $ROOT/results/figure7)
"""
import os, re, sys
import reference

OUT = sys.argv[1]
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
MODELS = ("shared", "independent", "correlated")
paper = {(r["dataset"], r["decision"], r["model"]): r for r in reference.values("figure7")}
pct = lambda text, m: float(re.search(rf"{m} ([0-9.]+)%", text).group(1))


def parse(d):  # {(decision, model): {cov_all, cov_q1..4, docs, base}} from em25's text outputs
    out = {}
    kr, cov = f"{OUT}/{d}/em25-kr.txt", f"{OUT}/{d}/em25-cov.txt"
    if os.path.exists(kr):
        lines = open(kr).read().splitlines()
        overall = next(l for l in lines if l.startswith("[calibration one-bit] nominal"))
        quart = [l for l in lines if l.startswith("[calibration one-bit] sharing quartile")]
        last = [l for l in lines if re.match(r"\s+-0\.1% \|", l)]
        base = float(re.search(r"([0-9.]+) cand", next(l for l in last if "| fixed:" in l)).group(1))
        for m in MODELS + ("fixed",):
            r = {"base": base}
            if m != "fixed":
                r["cov_all"] = pct(overall, m)
                for i, q in enumerate(quart, 1):
                    r[f"cov_q{i}"] = pct(q, m)
            r["docs"] = float(re.search(r"([0-9.]+) cand", next(l for l in last if f"| {m}:" in l)).group(1))
            out[("shortlist", m)] = r
    if os.path.exists(cov):
        lines = open(cov).read().splitlines()
        base = float(re.search(r"deployed shortlist mean ([0-9.]+)", lines[0]).group(1))
        quart = [l for l in lines if l.startswith("[calibration high-plane] sharing quartile")]
        last = [l for l in lines if re.match(r"\s+-0\.01% \|", l)]
        for m in MODELS:
            r = {"base": base,
                 "cov_all": float(re.search(r"([0-9.]+)% of", next(l for l in lines
                                            if l.startswith(f"[calibration high-plane] {m}:"))).group(1))}
            for i, q in enumerate(quart, 1):
                r[f"cov_q{i}"] = pct(q, m)
            r["docs"] = float(re.search(r"([0-9.]+) low-bit docs", next(l for l in last if f"| {m}:" in l)).group(1))
            out[("lowbit", m)] = r
    return out


fmt = lambda x, f: "-" if x is None else format(x, f)
cols = ("cov_q1", "cov_q2", "cov_q3", "cov_q4", "cov_all", "docs", "base")
tsv = [("dataset", "decision", "model") + cols]
print("Figure 7: error models on held-out set 2; coverage (%) at a nominal 99% overall [quartile range], and work per "
      "query at the strictest matched recall (% of base); paper under each row")
for d in NAMES:
    got = parse(d)
    if not got:
        continue
    for dec, title in (("shortlist", "one-bit shortlisting"), ("lowbit", "low-bit reads")):
        print(f"{NAMES[d]}, {title}")
        models = MODELS + (("fixed",) if dec == "shortlist" else ())
        for m in models:
            g, p = got.get((dec, m)), paper.get((d, dec, m))
            def line(r, num):
                if r is None:
                    return "-"
                q = [num(r.get(f"cov_q{i}")) for i in range(1, 5)]
                cov = "" if m == "fixed" else f"{num(r.get('cov_all')):6.2f}% [{min(q):.2f}-{max(q):.2f}]"
                return f"{cov:>24s}  {num(r['docs']):7.1f} docs ({100 * num(r['docs']) / num(r['base']):5.1f}%)"
            print(f"  {m:12s}{line(g, lambda x: x)}")
            print(f"  {'  paper':12s}{line(p, lambda x: float(x))}")
            if g:
                val = lambda c: ("nan" if g.get(c) is None else f"{g[c]:.1f}" if c in ("docs", "base")
                                 else "100" if g[c] == 100 else f"{g[c]:.2f}")  # the paper's data-file format
                tsv.append((d, dec, m) + tuple(val(c) for c in cols))
        s, i = got.get((dec, "shared")), got.get((dec, "independent"))
        ps, pi = paper.get((d, dec, "shared")), paper.get((d, dec, "independent"))
        if s and i and ps and pi:
            print(f"  shared winners' saving over independent: {100 * (1 - s['docs'] / i['docs']):.0f}% "
                  f"(paper {100 * (1 - float(ps['docs']) / float(pi['docs'])):.0f}%)")
with open(f"{OUT}/figure7.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/figure7.tsv")
