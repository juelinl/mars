#!/usr/bin/env python3
"""ColBERTv2 text encoding for the LEMUR training set (paper Sec. 4.3) and id-mapping checks.

  colbert_encode.py train-set COLLECTION OUT.bin --passages 4000 [--seed 0] [--bsize 256]
      sample --passages lines of COLLECTION uniformly without replacement (numpy default_rng(seed)), encode their
      text with the ColBERTv2 QUERY encoder (queryFromText, query_maxlen 32 incl. [MASK] padding), write OUT.bin in
      our queries.bin format (int32 Q, L, D, float32[Q x L x D]) and OUT.bin.ids (the sampled line numbers, int64).
      LEMUR's `lemur_mvr.py train --learn-queries OUT.bin --learn-first 0` then samples its n = 100,000 training
      tokens (and the n' = 16,384 OLS tokens) from these Q x 32 tokens, as in the paper.
  colbert_encode.py check-queries QUERIES.tsv QUERIES.bin [--n 16]
      re-encode the first --n queries and compare with QUERIES.bin (cosine per token): checks that the encoder here
      is the one that produced our query files.
  colbert_encode.py check-docs COLLECTION EMB DOCLENS [--ids 0,1,...] [--random 8 --seed 0]
      re-encode the given collection lines with the ColBERTv2 DOCUMENT encoder (CollectionEncoder.encode_passages,
      as the corpora were encoded) and compare with document i of EMB/DOCLENS: token count and per-token cosine
      (checks document id = line number).

The encoder calls replicate the scripts that produced the corpora's emb.bin / queries.bin: ColBERTConfig() defaults,
Checkpoint('colbert-ir/colbertv2.0'), query_maxlen from the config, queryFromText(..., to_cpu=True,
full_length_search=False). ColBERT = stanford-futuredata/ColBERT (baseline/plaid/upstream) on PYTHONPATH.
Passage text = ColBERT's Collection parsing of a TSV line (column 2; `title | text` if a third column exists).
"""
import argparse, json, os, sys, time
import numpy as np

CKPT = "colbert-ir/colbertv2.0"


def passage_of(line):
    pid, passage, *rest = line.strip("\n\r ").split("\t")
    if len(rest) >= 1:
        passage = rest[0] + " | " + passage
    return passage


def read_lines(path, ids):
    """Text of the given 0-based line numbers (one sequential scan)."""
    want = {int(i): None for i in ids}
    last = max(want)
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in want:
                want[i] = passage_of(line)
            if i >= last:
                break
    missing = [i for i, t in want.items() if t is None]
    if missing:
        raise SystemExit(f"lines not found: {missing[:5]}")
    return [want[int(i)] for i in ids]


def count_lines(path):
    n = 0
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            n += blk.count(b"\n")
    return n


def checkpoint():
    from colbert.infra import Run, RunConfig, ColBERTConfig
    from colbert.modeling.checkpoint import Checkpoint
    config = ColBERTConfig()
    ck = Checkpoint(CKPT, colbert_config=config)
    ck.query_tokenizer.query_maxlen = config.query_maxlen
    return config, ck


def encode_queries(ck, texts, bsize):
    Q = ck.queryFromText(texts, bsize=bsize if len(texts) > bsize else None, to_cpu=True, full_length_search=False)
    return Q.float().cpu().numpy().astype(np.float32)  # bsize=None path ignores to_cpu


def write_qbin(path, Q):
    with open(path, "wb") as f:
        np.array(Q.shape, np.int32).tofile(f)
        np.ascontiguousarray(Q, np.float32).tofile(f)


def cmd_train_set(a):
    import torch
    from colbert.infra import Run, RunConfig
    n = count_lines(a.collection)
    ids = np.sort(np.random.default_rng(a.seed).choice(n, a.passages, replace=False))
    t = time.time()
    texts = read_lines(a.collection, ids)
    t_read = time.time() - t
    with Run().context(RunConfig(nranks=max(1, torch.cuda.device_count()))):
        config, ck = checkpoint()
        t = time.time()
        Q = encode_queries(ck, texts, a.bsize)
        t_enc = time.time() - t
    write_qbin(a.out, Q)
    ids.astype(np.int64).tofile(a.out + ".ids")
    info = {"collection": a.collection, "collection_lines": n, "passages": int(len(ids)), "seed": a.seed,
            "shape": list(Q.shape), "tokens": int(Q.shape[0] * Q.shape[1]), "query_maxlen": config.query_maxlen,
            "checkpoint": CKPT, "device": "cuda" if torch.cuda.is_available() else "cpu",
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "read_s": round(t_read, 1), "encode_s": round(t_enc, 1),
            "norm_min": float(np.linalg.norm(Q, axis=2).min()), "norm_max": float(np.linalg.norm(Q, axis=2).max())}
    json.dump(info, open(a.out + ".json", "w"), indent=1)
    print(json.dumps(info), flush=True)


def cmd_check_queries(a):
    import torch
    from colbert.infra import Run, RunConfig
    texts = [l.rstrip("\n").split("\t")[1] for _, l in zip(range(a.n), open(a.queries_tsv, encoding="utf-8"))]
    Qn, L, D = (int(x) for x in np.fromfile(a.queries_bin, np.int32, 3))
    ref = np.memmap(a.queries_bin, np.float32, "r", 12, (Qn, L, D))[:a.n]
    with Run().context(RunConfig(nranks=max(1, torch.cuda.device_count()))):
        _, ck = checkpoint()
        Q = encode_queries(ck, texts, 128)
    cos = (Q * ref).sum(-1) / (np.linalg.norm(Q, axis=-1) * np.linalg.norm(ref, axis=-1))
    print(json.dumps({"check": "queries", "file": a.queries_bin, "n": a.n, "shape_new": list(Q.shape),
                      "cos_min": float(cos.min()), "cos_mean": float(cos.mean()),
                      "per_query_min": [round(float(c), 5) for c in cos.min(1)]}), flush=True)


def cmd_check_docs(a):
    import torch
    from colbert.infra import Run, RunConfig
    from colbert.indexing.collection_encoder import CollectionEncoder
    lens = np.fromfile(a.doclens, np.int32)[1:]
    off = np.r_[0, np.cumsum(lens, dtype=np.int64)]
    N, D = (int(x) for x in np.fromfile(a.emb, np.int32, 2))
    E = np.memmap(a.emb, np.float32, "r", 8, (N, D))
    ids = [int(x) for x in a.ids.split(",")] if a.ids else []
    if a.random:
        ids += sorted(np.random.default_rng(a.seed).choice(len(lens), a.random, replace=False).tolist())
    texts = read_lines(a.collection, ids)
    with Run().context(RunConfig(nranks=max(1, torch.cuda.device_count()))):
        config, ck = checkpoint()
        enc = CollectionEncoder(config, ck)
        embs, dl = enc.encode_passages(texts)
    embs = embs.float().cpu().numpy()
    o = np.r_[0, np.cumsum(dl)]
    rows = []
    for j, i in enumerate(ids):
        new = embs[o[j]:o[j + 1]]
        ref = np.asarray(E[off[i]:off[i + 1]])
        r = {"doc": i, "len_new": int(dl[j]), "len_ref": int(lens[i])}
        if len(new) == len(ref):
            cos = (new * ref).sum(1) / (np.linalg.norm(new, axis=1) * np.linalg.norm(ref, axis=1))
            r.update(cos_min=round(float(cos.min()), 5), cos_mean=round(float(cos.mean()), 5))
        # neighbour check: the same text against documents i-1 and i+1 (a shifted mapping would match those)
        for nb in (i - 1, i + 1):
            if 0 <= nb < len(lens) and lens[nb] == len(new):
                refn = np.asarray(E[off[nb]:off[nb + 1]])
                r[f"cos_mean_doc{nb}"] = round(float(((new * refn).sum(1)).mean()), 4)
        rows.append(r)
        print(json.dumps(r), flush=True)
    ok = all(r["len_new"] == r["len_ref"] and r.get("cos_min", 0) > 0.99 for r in rows)
    print(json.dumps({"check": "docs", "emb": a.emb, "collection": a.collection, "n": len(rows), "all_match": ok}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train-set")
    t.add_argument("collection"); t.add_argument("out")
    t.add_argument("--passages", type=int, default=4000); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--bsize", type=int, default=256)
    q = sub.add_parser("check-queries")
    q.add_argument("queries_tsv"); q.add_argument("queries_bin"); q.add_argument("--n", type=int, default=16)
    d = sub.add_parser("check-docs")
    d.add_argument("collection"); d.add_argument("emb"); d.add_argument("doclens")
    d.add_argument("--ids", default=""); d.add_argument("--random", type=int, default=0)
    d.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    {"train-set": cmd_train_set, "check-queries": cmd_check_queries, "check-docs": cmd_check_docs}[a.cmd](a)


if __name__ == "__main__":
    main()
