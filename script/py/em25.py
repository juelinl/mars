#!/usr/bin/env python3
"""Figure 7's analysis: the error models on the held-out sets (the paper's analysis code, unchanged).

Models: shared winners (Section 6), independent token errors, fully positively correlated token errors.
Inputs per corpus (script/sh/figure7.sh): kr.bin (--dump-shortlist, every refined candidate reranked at 8 bits), cov.bin
(--dump-intervals at the deployed setting), gt.tsv (set 1 then set 2), split.txt, queries.bin.
Set 1 fits scales and chooses operating settings; everything reported is on set 2.

1. Calibration at nominal 99%:
   one-bit shortlisting: the quantity Equation 7 uses. For every candidate D below rank k, the error in the score gap
     to rank k, g = (S_D - a R_D) - (S_k - a R_k), against the one-sided margin z_.99 * s * sd, with sd =
     sqrt(V_k + Vbar) (shared winners, Vbar from the eight block midpoints of the top k, as deployed),
     sqrt(2 sum_i |q_i|^2) (independent) or sqrt(2) sum_i |q_i| (fully correlated). a (slope of S on R within queries)
     and each model's s are fitted on set 1 (as --rerank-calibrate: s^2 = mean e^2 / var over the candidates).
   high plane: whether S_tilde -+ z_.995 sigma_d contains the full-code document score S8; sigma_d^2 from the
     high-plane winners: 21.25 sum_{i,i'} f^2 G_ii' [same winner] (shared), 21.25 sum_i f_i^2 |q_i|^2 (independent),
     (sum_i sqrt(21.25) f_i |q_i|)^2 (correlated). No fitted scale (the uniform low-plane variance is analytic).
2. Work at matched recall: each model sweeps its own multiplier (fixed shortlist: its length); on set 1 the smallest
   work reaching each prespecified recall target; on set 2 recall and work with a paired bootstrap CI for the
   difference against shared winners.
   shortlisting: Equation 7 with each model's margin; every retained document reranked with the full code;
     targets: set-1 Recall@100 within 0.5 / 0.2 / 0.1% (relative) of reranking the whole candidate pool;
     work: candidates per query and residual payload bytes (tokens x 132 B, the full 8-bit code; payload, not
     physical SSD reads).
   low-bit reads: Equation 9 (decide() of rerank/progressive.cpp, per-decision rule, k = 100, m = 10, audit mode) on
     the frozen deployed shortlists and high-plane scores; targets: set-1 Recall@100 within 0.1 / 0.05 / 0.01% of
     full-code reranking of the same shortlists; work: documents requiring low bits per query.
usage: em25.py DIR (DIR/{kr.bin,cov.bin,gt.tsv,split.txt,queries.bin}) [--part kr|cov|all]
"""
import heapq, os, sys
import numpy as np
from statistics import NormalDist

K, M, BYTES_PER_TOKEN, NBOOT = 100, 10, 132, 2000
Z99_ONE, Z99_TWO = NormalDist().inv_cdf(0.99), NormalDist().inv_cdf(0.995)
MODELS = ("shared", "independent", "correlated")
rng = np.random.default_rng(1)


def read_kr(path):
    raw = np.fromfile(path, dtype=np.uint8); off, out = 0, []
    while off + 12 <= len(raw):
        magic, n, nq = (int(x) for x in np.frombuffer(raw[off:off + 12], dtype=np.uint32))
        assert magic == 0x4B524431, hex(magic)
        if off + 12 + 24 * n > len(raw):
            break  # a query still being written
        off += 12
        rows = np.frombuffer(raw[off:off + 24 * n], dtype=np.uint8).reshape(n, 24); off += 24 * n
        ids = rows[:, :8].copy().view(np.uint32).reshape(n, 2); v = rows[:, 8:].copy().view(np.float32).reshape(n, 4)
        out.append(dict(doc=ids[:, 0].astype(np.int64), len=ids[:, 1].astype(np.int64), R=v[:, 0].astype(np.float64),
                        S=v[:, 1].astype(np.float64), V=v[:, 3].astype(np.float64)))
    return out


def read_cov(path):
    raw = np.memmap(path, dtype=np.uint8, mode="r"); off, out = 0, []
    while off + 16 <= len(raw):
        magic, nq, n, per = (int(x) for x in np.frombuffer(raw[off:off + 16], dtype=np.uint32))
        assert magic == 0x564F4351, hex(magic)
        size = 4 * (nq + nq * nq) + 4 * n * (3 + nq * per)
        if off + 16 + size > len(raw):
            break
        off += 16
        head = np.frombuffer(raw[off:off + 4 * (nq + nq * nq)], dtype=np.float32).astype(np.float64); off += 4 * (nq + nq * nq)
        width, G = head[:nq], head[nq:].reshape(nq, nq)
        w = 3 + nq * per
        rows = np.frombuffer(raw[off:off + 4 * n * w], dtype=np.float32).reshape(n, w); off += 4 * n * w
        tok = rows[:, 3:].reshape(n, nq, per)
        t4 = tok[:, :, 0].astype(np.int64); s4 = tok[:, :, 1].astype(np.float64); f = tok[:, :, 2].astype(np.float64)
        s8max = tok[:, :, 4].astype(np.float64)
        count = rows[:, 1]
        ok = count > 0
        mid = np.where(ok, s4.sum(1), -np.inf); S8 = np.where(ok, s8max.sum(1), -np.inf)
        # sigma^2 per model. Same winner -> same factor, so shared = 21.25 sum_{i,i'} f_i f_i' G_ii' [t_i = t_i'].
        u = np.sqrt(21.25) * f  # per (doc, token): sqrt(21.25) f_i; times |q_i| below where needed
        same = (t4[:, :, None] == t4[:, None, :])
        shared = np.einsum("di,dj,ij,dij->d", u, u, G, same)
        qn = np.sqrt(np.diag(G))
        indep = ((u * qn) ** 2).sum(1)
        corr = (u * qn).sum(1) ** 2
        out.append(dict(doc=rows[:, 0].copy().view(np.uint32).astype(np.int64), ok=ok, mid=mid, S8=S8,
                        var=dict(shared=np.where(ok, shared, 0), independent=np.where(ok, indep, 0),
                                 correlated=np.where(ok, corr, 0)),
                        nosharing=ok & (same.sum((1, 2)) == same.shape[1])))
    return out


def read_gt(path, nq):
    top = [[] for _ in range(nq)]
    for line in open(path):
        q, d, r = line.split("\t")[:3]; q = int(q)
        if q < nq:
            top[q].append((int(r), int(d)))
    return [np.array([d for _, d in sorted(v)][:K]) for v in top]


def query_norms(path, nq_used):
    raw = np.fromfile(path, dtype=np.uint8)
    n, nq, dim = (int(x) for x in np.frombuffer(raw[:12], dtype=np.uint32))
    Q = np.frombuffer(raw[12:], dtype=np.float32).reshape(n, nq, dim)[:nq_used].astype(np.float64)
    nrm = np.sqrt((Q ** 2).sum(2))
    return (nrm ** 2).sum(1), nrm.sum(1), nrm


def boot_ci(diff):
    idx = rng.integers(0, len(diff), size=(NBOOT, len(diff)))
    m = diff[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def pick(curve_work, curve_rec, target):
    """Smallest set-1 work among settings whose set-1 recall reaches the target (None if none does)."""
    ok = np.where(curve_rec >= target - 1e-12)[0]
    return None if not len(ok) else int(ok[np.argmin(curve_work[ok])])


# ---------------------------------------------------------------------------------------------- shortlisting
def shortlist_part(D, out):
    Q = read_kr(f"{D}/kr.bin"); n1, n2 = (int(x) for x in open(f"{D}/split.txt").read().split())
    nq = len(Q); assert nq == n1 + n2, (nq, n1, n2)
    gt = read_gt(f"{D}/gt.tsv", nq)
    N2, N1, nrm = query_norms(f"{D}/queries.bin", nq)
    print(f"[kr] {nq} queries ({n1} + {n2}); pool {min(len(q['R']) for q in Q)}-{max(len(q['R']) for q in Q)}; "
          f"query-token norms {nrm.min():.4f}..{nrm.max():.4f}; sum|q|^2 {N2.min():.2f}..{N2.max():.2f}", file=out)
    mono = all(np.all(np.diff(q["R"]) <= 1e-6) for q in Q)
    print(f"[kr] pool in descending refinement order: {mono}", file=out)
    if not mono:
        for q in Q:
            o = np.argsort(-q["R"], kind="stable")
            for key in ("doc", "len", "R", "S", "V"):
                q[key] = q[key][o]
    set1, set2 = range(n1), range(n1, nq)
    # Vbar and V_k per query (deployed sampling: middle of each of 8 equal blocks of the top k)
    at = [min(K - 1, (2 * j + 1) * K // (2 * 8)) for j in range(8)]
    for q in Q:
        q["Vk"], q["Vbar"] = q["V"][K - 1], q["V"][at].mean()
    # slope a (within-query) and scales on set 1, over every candidate (as --rerank-calibrate)
    xy = sum(float(((q["R"] - q["R"].mean()) * (q["S"] - q["S"].mean())).sum()) for q in (Q[i] for i in set1))
    xx = sum(float(((q["R"] - q["R"].mean()) ** 2).sum()) for q in (Q[i] for i in set1))
    a = xy / xx
    def e_of(q):
        e = q["S"] - a * q["R"]; return e - e.mean()
    E1 = [(e_of(Q[i]), i) for i in set1]
    s = dict(shared=np.sqrt(np.mean(np.concatenate([e ** 2 / Q[i]["V"] for e, i in E1]))),
             independent=np.sqrt(np.mean(np.concatenate([e ** 2 / N2[i] for e, i in E1]))),
             correlated=np.sqrt(np.mean(np.concatenate([e ** 2 / N1[i] ** 2 for e, i in E1]))))
    print(f"[kr] fit on set 1: a {a:.5f}; scales s/a (gamma): " + ", ".join(f"{m} {s[m] / a:.4f}" for m in MODELS), file=out)
    def gap_sd(m, i):  # sd of the score-gap error for the candidates below rank k (S units, before s)
        q = Q[i]
        return {"shared": np.sqrt(q["Vk"] + q["Vbar"]), "independent": np.sqrt(2 * N2[i]),
                "correlated": np.sqrt(2) * N1[i]}[m]
    # 1. calibration on set 2
    cov = {}
    for m in MODELS:
        hit = tot = 0
        for i in set2:
            q = Q[i]; e = q["S"] - a * q["R"]; g = e[K:] - e[K - 1]
            hit += int((g <= Z99_ONE * s[m] * gap_sd(m, i)).sum()); tot += len(g)
        cov[m] = (hit / tot, tot)
    print("[calibration one-bit] nominal 99% one-sided margin of Equation 7 (score-gap error to rank k), set 2: " +
          ", ".join(f"{m} {100 * cov[m][0]:.2f}%" for m in MODELS) + f" ({cov['shared'][1]} candidate pairs)", file=out)
    # coverage by winner sharing: set-2 queries in quartiles of (V_k + Vbar) / (2 sum |q|^2), the shared-winner
    # variance relative to the independent one (1 = no sharing at the k-th and the sampled documents)
    ratio = np.array([(Q[i]["Vk"] + Q[i]["Vbar"]) / (2 * N2[i]) for i in set2])
    edges = np.quantile(ratio, [0.25, 0.5, 0.75])
    grp = np.searchsorted(edges, ratio)
    for gq in range(4):
        qs = [i for i, g in zip(set2, grp) if g == gq]
        cells = []
        for m in MODELS:
            hit = tot = 0
            for i in qs:
                q = Q[i]; e = q["S"] - a * q["R"]; g = e[K:] - e[K - 1]
                hit += int((g <= Z99_ONE * s[m] * gap_sd(m, i)).sum()); tot += len(g)
            cells.append(f"{m} {100 * hit / tot:.2f}%")
        print(f"[calibration one-bit] sharing quartile {gq + 1} (ratio {ratio[grp == gq].min():.2f}-{ratio[grp == gq].max():.2f}, "
              f"{len(qs)} queries): " + ", ".join(cells), file=out)
    # 2. matched recall: per query, recall of the top 100 of the first c candidates, for every c
    def prefix_recall(q, g):
        gs = set(g.tolist()); heap = []; hits = 0; rec = np.zeros(len(q["S"]) + 1)
        for c, (sc, d) in enumerate(zip(q["S"], q["doc"]), 1):
            item = (sc, -c, d)
            if len(heap) < K:
                heapq.heappush(heap, item); hits += d in gs
            elif item > heap[0]:
                old = heapq.heapreplace(heap, item); hits += (d in gs) - (old[2] in gs)
            rec[c] = hits / K
        return rec
    PR = [prefix_recall(Q[i], gt[i]) for i in range(nq)]
    CB = [np.concatenate([[0], np.cumsum(Q[i]["len"])]) * BYTES_PER_TOKEN for i in range(nq)]
    def counts(rule, p, i):
        q = Q[i]; L = len(q["R"])
        if rule == "fixed":
            return min(int(p), L)
        thr = q["R"][K - 1] - p * (s[rule] / a) * gap_sd(rule, i)
        return max(K, int(np.searchsorted(-q["R"], -thr, side="right")))
    zs = np.round(np.arange(0, 6.0001, 0.02), 4)
    Lmin = min(len(q["R"]) for q in Q)
    params = {"fixed": np.unique(np.linspace(K, Lmin, 400).astype(int)), **{m: zs for m in MODELS}}
    def evaluate(rule, p, qs):
        c = np.array([counts(rule, p, i) for i in qs])
        return c, np.array([PR[i][cc] for i, cc in zip(qs, c)]), np.array([CB[i][cc] for i, cc in zip(qs, c)])
    curves = {}
    for rule, ps in params.items():
        rows = []
        for p in ps:
            c1, r1, b1 = evaluate(rule, p, set1); c2, r2, b2 = evaluate(rule, p, set2)
            rows.append((p, c1.mean(), r1.mean(), b1.mean(), c2.mean(), r2.mean(), b2.mean()))
        curves[rule] = np.array(rows)
    ceil1 = np.mean([PR[i][len(Q[i]["R"])] for i in set1]); ceil2 = np.mean([PR[i][len(Q[i]["R"])] for i in set2])
    print(f"[shortlist] pool ceiling Recall@100: set 1 {ceil1:.4f}, set 2 {ceil2:.4f}", file=out)
    with open(f"{D}/em25-shortlist-curves.tsv", "w") as f:
        f.write("rule\tparam\tcand1\trec1\tbytes1\tcand2\trec2\tbytes2\n")
        for rule, cv in curves.items():
            for r in cv:
                f.write(f"{rule}\t{r[0]:g}\t" + "\t".join(f"{x:.6g}" for x in r[1:]) + "\n")
    print("[shortlist] target | rule: param, set-2 Recall@100, candidates/query, payload MB/query, "
          "paired diff vs shared (candidates, MB) [95% CI]", file=out)
    for eps in (0.005, 0.002, 0.001):
        tgt = ceil1 * (1 - eps); chosen = {}
        for rule in ("shared", "independent", "correlated", "fixed"):
            j = pick(curves[rule][:, 1], curves[rule][:, 2], tgt)
            chosen[rule] = None if j is None else curves[rule][j, 0]
        base = None
        if chosen["shared"] is not None:
            base = evaluate("shared", chosen["shared"], set2)
        for rule in ("shared", "independent", "correlated", "fixed"):
            if chosen[rule] is None:
                print(f"  -{100 * eps:.1f}% | {rule}: no setting reaches the set-1 target {tgt:.4f}", file=out); continue
            c, r, b = evaluate(rule, chosen[rule], set2)
            extra = ""
            if base is not None and rule != "shared":
                dc, db = c - base[0], (b - base[2]) / 1e6
                extra = (f"; diff {dc.mean():+.1f} [{boot_ci(dc)[0]:+.1f}, {boot_ci(dc)[1]:+.1f}] cand, "
                         f"{db.mean():+.3f} [{boot_ci(db)[0]:+.3f}, {boot_ci(db)[1]:+.3f}] MB "
                         f"({100 * dc.mean() / base[0].mean():+.1f}% cand, {100 * db.mean() * 1e6 / base[2].mean():+.1f}% bytes)")
            print(f"  -{100 * eps:.1f}% | {rule}: {chosen[rule]:g}, R@100 {r.mean():.4f}, {c.mean():.1f} cand, "
                  f"{b.mean() / 1e6:.3f} MB{extra}", file=out)
    return dict(a=a, s=s)


# ---------------------------------------------------------------------------------------------- low-bit reads
def decide(mid, var, S8, zp):
    """rerank/progressive.cpp progressive_rerank::decide, per-decision rule, audit (nothing dropped), reads = all."""
    n = len(mid); kk = min(K, n); mm = min(max(M, 1), kk)
    order = np.lexsort((np.arange(n), -mid))  # mid descending, ties by index
    sig = np.sqrt(var)
    ref_k, ref_m = order[kk - 1], order[mm - 1]; ref_k1 = order[kk] if n > kk else n
    def apart(hi, lo):  # vectorized over lo or hi
        return (mid[hi] - mid[lo]) > zp * np.sqrt(sig[hi] ** 2 + sig[lo] ** 2)
    j = np.arange(n)
    out = (n > kk) & (j != ref_k) & apart(ref_k, j)
    certain = np.ones(n, bool) if n <= kk else ((j != ref_k1) & apart(j, ref_k1))
    lead = (j == ref_m) | ~apart(ref_m, j)
    read = ~out & (~certain | (mm == kk) | lead)
    score = np.where(out, -np.inf, np.where(read, S8, mid))
    top = np.lexsort((j, -score))[:K]
    return read, top


def lowbit_part(D, out):
    Q = read_cov(f"{D}/cov.bin"); n1, n2 = (int(x) for x in open(f"{D}/split.txt").read().split())
    nq = len(Q); assert nq == n1 + n2, (nq, n1, n2)
    gt = read_gt(f"{D}/gt.tsv", nq)
    set1, set2 = range(n1), range(n1, nq)
    sizes = np.array([len(q["mid"]) for q in Q])
    print(f"[cov] {nq} queries; deployed shortlist mean {sizes[n1:].mean():.1f} documents (set 2); empty documents "
          f"{sum(int((~q['ok']).sum()) for q in Q)}", file=out)
    # implementation check: no shared winner in a document -> shared variance == independent variance
    d = [np.abs(q["var"]["shared"][q["nosharing"]] - q["var"]["independent"][q["nosharing"]]) /
         np.maximum(q["var"]["independent"][q["nosharing"]], 1e-30) for q in Q]
    d = np.concatenate(d); frac = np.mean(np.concatenate([q["nosharing"][q["ok"]] for q in Q]))
    print(f"[check] documents with no shared high-plane winner: {100 * frac:.1f}%; there max |shared - independent| / "
          f"independent = {d.max() if len(d) else 0:.2e}", file=out)
    # 1. calibration on set 2: |S8 - S_tilde| <= z_.995 sigma
    for m in MODELS:
        hit = tot = 0
        for i in set2:
            q = Q[i]; ok = q["ok"]
            hit += int((np.abs(q["S8"][ok] - q["mid"][ok]) <= Z99_TWO * np.sqrt(q["var"][m][ok])).sum()); tot += int(ok.sum())
        print(f"[calibration high-plane] {m}: {100 * hit / tot:.2f}% of {tot} shortlisted documents inside the nominal 99% "
              f"interval (set 2)", file=out)
    # coverage by winner sharing: documents in quartiles of sigma_shared^2 / sigma_independent^2 (1 = no shared winner)
    rat = np.concatenate([Q[i]["var"]["shared"][Q[i]["ok"]] / Q[i]["var"]["independent"][Q[i]["ok"]] for i in set2])
    err = np.concatenate([np.abs(Q[i]["S8"][Q[i]["ok"]] - Q[i]["mid"][Q[i]["ok"]]) for i in set2])
    vv = {m: np.concatenate([Q[i]["var"][m][Q[i]["ok"]] for i in set2]) for m in MODELS}
    edges = np.quantile(rat, [0.25, 0.5, 0.75]); grp = np.searchsorted(edges, rat)
    for gq in range(4):
        sel = grp == gq
        print(f"[calibration high-plane] sharing quartile {gq + 1} (ratio {rat[sel].min():.2f}-{rat[sel].max():.2f}, "
              f"{int(sel.sum())} documents): " +
              ", ".join(f"{m} {100 * np.mean(err[sel] <= Z99_TWO * np.sqrt(vv[m][sel])):.2f}%" for m in MODELS), file=out)
    # reference: full-code reranking of the same shortlist
    def ref_top(q):
        j = np.arange(len(q["S8"])); return np.lexsort((j, -q["S8"]))[:K]
    REF = [ref_top(q) for q in Q]
    def metrics(i, top):
        q = Q[i]; docs = q["doc"][top]; g = gt[i]
        r100 = len(np.intersect1d(docs, g)) / K
        r10 = len(np.intersect1d(docs[:M], g[:M])) / M
        same10 = bool(np.array_equal(docs[:M], q["doc"][REF[i][:M]]))
        return r100, r10, same10
    ref1 = np.mean([metrics(i, REF[i])[0] for i in set1]); ref2 = np.mean([metrics(i, REF[i])[0] for i in set2])
    ref2_10 = np.mean([metrics(i, REF[i])[1] for i in set2])
    print(f"[lowbit] full-code reranking of the deployed shortlists: Recall@100 set 1 {ref1:.4f}, set 2 {ref2:.4f}; "
          f"Recall@10 set 2 {ref2_10:.4f}", file=out)
    # validation: the shared model at the deployed confidence (0.99) against the engine's audit run
    z_dep = round(NormalDist().inv_cdf(0.99), 4)
    zs = np.array(sorted(set(np.round(np.arange(0, 8.0001, 0.05), 4).tolist()) | {z_dep}))
    rows = {m: [] for m in MODELS}
    per = {}
    for m in MODELS:
        for zp in zs:
            res = [decide(Q[i]["mid"], Q[i]["var"][m], Q[i]["S8"], zp) for i in range(nq)]
            reads = np.array([r.sum() for r, _ in res]); met = np.array([metrics(i, t) for i, (_, t) in enumerate(res)])
            rows[m].append((zp, reads[:n1].mean(), met[:n1, 0].mean(), reads[n1:].mean(), met[n1:, 0].mean(),
                            met[n1:, 1].mean(), met[n1:, 2].mean()))
            per[(m, zp)] = (reads, met)
        rows[m] = np.array(rows[m])
    # the engine's own decisions (audit: 0 out, 1 low plane, 2 kept estimate), per document
    import json
    eng = {}
    for line in open(f"{D}/cov.out"):
        if line.startswith('{"query"'):
            v = json.loads(line); a = v.get("progressive_audit")
            if a:
                eng[v["query"]] = (np.array(a["docs"], dtype=np.int64), np.array(a["decision"]) == 1)
    same = tot = qsame = qn = 0
    for i in range(nq):
        if i not in eng:
            continue
        r, _ = decide(Q[i]["mid"], Q[i]["var"]["shared"], Q[i]["S8"], z_dep)
        d, er = eng[i]
        if len(d) != len(r) or not np.array_equal(d, Q[i]["doc"]):
            continue
        same += int((r == er).sum()); tot += len(r); qsame += bool(np.array_equal(r, er)); qn += 1
    print(f"[lowbit] replay vs engine at the deployed confidence 0.99 (shared winners, z' {z_dep}): per-document read "
          f"decisions equal {100 * same / max(tot, 1):.3f}% of {tot}; queries identical {qsame}/{qn}; set-2 low-bit docs "
          f"replay {per[('shared', z_dep)][0][n1:].mean():.1f} vs engine "
          f"{np.mean([eng[i][1].sum() for i in set2 if i in eng]):.1f}/query", file=out)
    with open(f"{D}/em25-lowbit-curves.tsv", "w") as f:
        f.write("model\tz\treads1\trec1\treads2\trec2\trec10_2\ttop10same2\n")
        for m in MODELS:
            for r in rows[m]:
                f.write(f"{m}\t{r[0]:g}\t" + "\t".join(f"{x:.6g}" for x in r[1:]) + "\n")
    print("[lowbit] target | model: z', set-2 Recall@100, Recall@10, ordered top-10 = full code, low-bit docs/query, "
          "paired diff vs shared [95% CI]", file=out)
    for eps in (0.001, 0.0005, 0.0001):
        tgt = ref1 * (1 - eps); chosen = {}
        for m in MODELS:
            j = pick(rows[m][:, 1], rows[m][:, 2], tgt); chosen[m] = None if j is None else rows[m][j, 0]
        for m in MODELS:
            if chosen[m] is None:
                print(f"  -{100 * eps:.2f}% | {m}: no setting reaches the set-1 target", file=out); continue
            reads, met = per[(m, chosen[m])]
            extra = ""
            if m != "shared" and chosen["shared"] is not None:
                b = per[("shared", chosen["shared"])][0]
                dd = (reads - b)[n1:].astype(float); lo, hi = boot_ci(dd)
                extra = f"; diff {dd.mean():+.1f} [{lo:+.1f}, {hi:+.1f}] ({100 * dd.mean() / b[n1:].mean():+.1f}%)"
            print(f"  -{100 * eps:.2f}% | {m}: {chosen[m]:g}, R@100 {met[n1:, 0].mean():.4f}, R@10 {met[n1:, 1].mean():.4f}, "
                  f"top-10 {100 * met[n1:, 2].mean():.1f}%, {reads[n1:].mean():.1f} low-bit docs{extra}", file=out)


if __name__ == "__main__":
    D = sys.argv[1]; part = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "all"
    out = sys.stdout
    if part in ("kr", "all"):
        shortlist_part(D, out)
    if part in ("cov", "all"):
        lowbit_part(D, out)
