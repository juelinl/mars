#!/usr/bin/env python3
"""Relevance of search outputs against the corpora's human relevance labels, the same way for MARS and the baselines.

  relevance.py score QRELS OUT... [--queries FIRST:COUNT]  # per (output file, setting), the last pass
  relevance.py exact QRELS GT                               # exact MaxSim's relevance (the ground truth's ranking)
  relevance.py qrels lotte QAS_JSONL OUT                    # how QRELS was made: LoTTE pooled search, qas.search.jsonl
  relevance.py qrels msmarco QUERIES_ORIG_TSV QRELS_TSV OUT # MS MARCO dev.small: original-id queries + qrels

QRELS ($DATA/<d>/raw/qrels.tsv; HotpotQA: raw/test/qrels.tsv) has one line per label, `query_index<TAB>document<TAB>
relevance`: query_index = position in queries.bin, document = our document id (= line of the text collection).
  - LoTTE: line i of qas.search.jsonl is query i of queries.bin (its "qid" equals i); answer_pids are pooled passage
    ids = our document ids; relevance 1.
  - MS MARCO: queries.bin is queries.dev.small.tsv in file order, so query_index i is the original qid on line i of
    the unmodified file; passage id = collection line = our document id.
  - HotpotQA: BEIR's test qrels mapped the same way.

`score` reads the per-query JSON rows every system's search.sh writes ({"query", "config", "pass", "ids"}) and prints a
TSV row per (file, setting) for the last pass: run setting queries MRR@10 Success@5 nDCG@10 R@100 R@1000.
MRR@10: reciprocal rank of the first relevant document in the top 10 (MS MARCO's metric). Success@5: a relevant
document in the top 5 (LoTTE's). nDCG@10: gain rel / log2(rank + 1), ideal from the labels (trec_eval, BEIR). R@k:
fraction of a query's relevant documents in the top k. Means are over the scored queries with at least one relevant
document (every evaluation query has one). --queries restricts to query indexes [FIRST, FIRST + COUNT).
"""
import collections, json, math, os, sys

COLS = ("MRR@10", "Success@5", "nDCG@10", "R@100", "R@1000")


def qrels_lotte(qas, out):
    n = 0
    with open(qas) as f, open(out, "w") as g:
        for i, line in enumerate(f):
            r = json.loads(line)
            if int(r["qid"]) != i:
                sys.exit(f"{qas}: line {i} has qid {r['qid']} (expected the line number)")
            for d in r["answer_pids"]:
                g.write(f"{i}\t{int(d)}\t1\n")
                n += 1
    print(f"{i + 1} queries, {n} labels -> {out}", file=sys.stderr)


def qrels_msmarco(queries, qrels, out):
    pos = {line.split("\t", 1)[0]: i for i, line in enumerate(open(queries))}
    missing = sum(1 for l in open(qrels) if l.split()[0] not in pos)
    if missing:
        sys.exit(f"{missing} qrels rows have a qid not in {queries}")
    rows = sorted((pos[p[0]], int(p[2]), int(p[3])) for p in (l.split() for l in open(qrels)))
    with open(out, "w") as g:
        for q, d, rel in rows:
            g.write(f"{q}\t{d}\t{rel}\n")
    print(f"{len(pos)} queries, {len(rows)} labels -> {out}", file=sys.stderr)


def load_qrels(path):
    rel = collections.defaultdict(dict)
    for line in open(path):
        q, d, r = line.split()[:3]
        if int(r) > 0:
            rel[int(q)][int(d)] = int(r)
    return rel


def metrics(ids, rel):
    m = {}
    first = next((i for i, d in enumerate(ids[:10]) if d in rel), None)
    m["MRR@10"] = 0.0 if first is None else 1.0 / (first + 1)
    m["Success@5"] = float(any(d in rel for d in ids[:5]))
    dcg = sum(rel.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ids[:10]))
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(sorted(rel.values(), reverse=True)[:10]))
    m["nDCG@10"] = dcg / idcg if idcg else 0.0
    for k in (100, 1000):
        m[f"R@{k}"] = len(set(ids[:k]) & rel.keys()) / len(rel)
    return m


def mean_metrics(ranked, rel):  # ranked: query -> ids in rank order; the mean over the queries with labels
    s, n = collections.Counter(), 0
    for q, ids in ranked.items():
        if rel.get(q):
            s.update(metrics(ids, rel[q]))
            n += 1
    return {k: s[k] / n for k in COLS} if n else {}, n


def scores(qrels, path, rng=None):
    """{setting: (metrics, queries)} of one output file's last pass."""
    rel, rows = load_qrels(qrels), collections.defaultdict(dict)
    for line in open(path):
        if line.startswith('{"query"'):
            r = json.loads(line)
            if rng is None or rng[0] <= r["query"] < rng[0] + rng[1]:
                rows[(r["config"], r["pass"])][r["query"]] = r["ids"]
    if not rows:
        return {}
    last = max(p for _, p in rows)
    return {c: mean_metrics(rows[(c, last)], rel) for c in dict.fromkeys(c for c, _ in rows)}


def exact(qrels, gt):
    """Exact MaxSim's relevance: the ground truth's documents (query, document, rank) in rank order."""
    ranked = collections.defaultdict(list)
    for line in open(gt):
        a = line.split()
        if a and a[0].isdigit():
            ranked[int(a[0])].append((int(a[2]), int(a[1])))
    return mean_metrics({q: [d for _, d in sorted(v)] for q, v in ranked.items()}, load_qrels(qrels))


def main(a):
    if a[:2] == ["qrels", "lotte"] and len(a) == 4:
        return qrels_lotte(a[2], a[3])
    if a[:2] == ["qrels", "msmarco"] and len(a) == 5:
        return qrels_msmarco(a[2], a[3], a[4])
    if a[:1] == ["exact"] and len(a) == 3:
        m, n = exact(a[1], a[2])
        print("queries\t" + "\t".join(COLS))
        return print(f"{n}\t" + "\t".join(f"{m[k]:.4f}" for k in COLS))
    if a[:1] == ["score"] and len(a) >= 3:
        rng, outs, it = None, [], iter(a[2:])
        for x in it:
            if x == "--queries":
                f, n = next(it).split(":")
                rng = (int(f), int(n))
            else:
                outs.append(x)
        print("run\tsetting\tqueries\t" + "\t".join(COLS))
        for f in outs:
            name = os.path.basename(f).rsplit(".out", 1)[0]
            for c, (m, n) in scores(a[1], f, rng).items():
                if n:
                    print(f"{name}\t{c}\t{n}\t" + "\t".join(f"{m[k]:.4f}" for k in COLS))
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
