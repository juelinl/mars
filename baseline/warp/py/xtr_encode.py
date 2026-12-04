#!/usr/bin/env python3
"""XTR token embeddings (google/xtr-base-en) of a text collection and its queries, in the formats of dataset/README.md.

  xtr_encode.py docs COLLECTION.tsv OUT_PREFIX --shard I --shards S      -> OUT_PREFIX.I.{emb.f32,doclens.i32}
  xtr_encode.py merge OUT_DIR PREFIX S                                     -> OUT_DIR/{emb.bin,doclens.bin}
  xtr_encode.py queries QUESTIONS.tsv OUT/queries.bin                      (float32[Q][32][128], padding rows 0)
  xtr_encode.py check COLLECTION.tsv EMB_DIR [--docs 64]                   (vs WARP's own pad-to-512 path)

The encoding is upstream WARP's (upstream/warp/modeling/xtr.py: XTRTokenizer, XTR.forward, XTRCheckpoint.docFromText
and queryFromText), restated here so it runs on a CUDA GPU without WARP's package: lowercase; T5 tokenizer with
truncation at 512 (documents) / 32 (queries); T5 encoder last hidden state -> 768x128 linear (2_Dense, no bias) ->
zero where input_ids == 0 -> L2 normalize; a document keeps its first sum(attention_mask) vectors (the </s> token
included), a query keeps all 32 rows (padding rows are zero; WARP masks them by count_nonzero). float32 throughout,
no autocast, TF32 off. WARP pads every document to 512; here a batch is padded to its longest document, which
under T5's attention mask leaves the kept vectors unchanged (`check` compares the two on a sample).
COLLECTION.tsv: `id<TAB>text`, id = line number (checked; --no-id-check for HotpotQA's corpus.tsv, whose id column
is the literal word "id": its documents are in line order, as checked against the ColBERTv2 embeddings);
QUESTIONS.tsv: `qid<TAB>text`, in queries.bin order.
"""
import argparse, os, sys, time
import numpy as np
import torch

MODEL = "google/xtr-base-en"
DOC_MAXLEN, QUERY_MAXLEN, DIM = 512, 32, 128
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


def build():
    from transformers import AutoTokenizer, AutoModel, logging
    from huggingface_hub import hf_hub_download
    logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(MODEL)
    enc = AutoModel.from_pretrained(MODEL, use_safetensors=True).encoder.cuda().eval()
    lin = torch.nn.Linear(768, DIM, bias=False)
    lin.load_state_dict({"weight": torch.load(hf_hub_download(MODEL, "2_Dense/pytorch_model.bin"),
                                              map_location="cpu")["linear.weight"]})
    return tok, enc, lin.cuda().eval()


@torch.no_grad()
def forward(enc, lin, ids, mask):
    x = lin(enc(input_ids=ids, attention_mask=mask).last_hidden_state)
    x = x * (ids != 0).unsqueeze(2).float()
    return torch.nn.functional.normalize(x, dim=2)


def read_texts(path, lo=0, hi=None, check_ids=True):
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < lo: continue
            if hi is not None and i >= hi: break
            pid, _, text = line.rstrip("\n").partition("\t")
            if check_ids and int(pid) != i:
                raise SystemExit(f"{path}: line {i} has id {pid}")
            out.append(text)
    return out


def count_lines(path):
    with open(path, "rb") as f:
        return sum(1 for _ in f)


def encode_docs(tok, enc, lin, texts, budget):
    """[(vectors float32[len][128])] in input order; batches by length, padded to the batch's longest document."""
    t = tok([s.lower() for s in texts], truncation=True, max_length=DOC_MAXLEN)["input_ids"]
    order = sorted(range(len(t)), key=lambda i: len(t[i]))
    out = [None] * len(t)
    i = 0
    while i < len(order):
        j = i + 1   # ascending lengths: the batch's padded size is (j - i) * length of its last document
        while j < len(order) and (j + 1 - i) * len(t[order[j]]) <= budget:
            j += 1
        b = order[i:j]; L = len(t[b[-1]])
        ids = torch.zeros((len(b), L), dtype=torch.long); mask = torch.zeros((len(b), L), dtype=torch.long)
        for r, k in enumerate(b):
            ids[r, :len(t[k])] = torch.tensor(t[k]); mask[r, :len(t[k])] = 1
        y = forward(enc, lin, ids.cuda(), mask.cuda()).cpu()
        for r, k in enumerate(b):
            out[k] = y[r, :len(t[k])].numpy()
        i = j
    return out


def cmd_docs(a):
    tok, enc, lin = build()
    M = count_lines(a.collection)
    lo, hi = M * a.shard // a.shards, M * (a.shard + 1) // a.shards
    shard_texts = read_texts(a.collection, lo, hi, check_ids=not a.no_id_check)
    t0 = time.time(); ntok = 0
    with open(f"{a.out}.{a.shard}.emb.f32.tmp", "wb") as fe, open(f"{a.out}.{a.shard}.doclens.i32.tmp", "wb") as fl:
        for b0 in range(lo, hi, a.block):
            texts = shard_texts[b0 - lo:min(hi, b0 + a.block) - lo]
            vecs = encode_docs(tok, enc, lin, texts, a.budget)
            for v in vecs:
                fe.write(np.ascontiguousarray(v, dtype=np.float32).tobytes())
            np.array([len(v) for v in vecs], dtype=np.int32).tofile(fl)
            ntok += sum(len(v) for v in vecs)
            done = min(hi, b0 + a.block) - lo
            print(f"shard {a.shard}: {done}/{hi - lo} docs, {ntok} tokens, {time.time() - t0:.0f} s, "
                  f"{done / (time.time() - t0):.0f} docs/s", flush=True)
    for x in ("emb.f32", "doclens.i32"):
        os.replace(f"{a.out}.{a.shard}.{x}.tmp", f"{a.out}.{a.shard}.{x}")
    print(f"shard {a.shard} done: docs {lo}..{hi - 1}, {ntok} tokens", flush=True)


def cmd_merge(a):
    lens = [np.fromfile(f"{a.prefix}.{s}.doclens.i32", dtype=np.int32) for s in range(a.shards)]
    dl = np.concatenate(lens); N = int(dl.astype(np.int64).sum())
    for s in range(a.shards):
        sz = os.path.getsize(f"{a.prefix}.{s}.emb.f32")
        if sz != int(lens[s].astype(np.int64).sum()) * DIM * 4:
            raise SystemExit(f"shard {s}: {sz} bytes for {lens[s].sum()} tokens")
    with open(f"{a.out_dir}/doclens.bin.tmp", "wb") as f:
        np.array([len(dl)], dtype=np.int32).tofile(f); dl.tofile(f)
    with open(f"{a.out_dir}/emb.bin.tmp", "wb") as f:
        np.array([N, DIM], dtype=np.int32).tofile(f)
        for s in range(a.shards):
            with open(f"{a.prefix}.{s}.emb.f32", "rb") as g:
                while True:
                    buf = g.read(1 << 28)
                    if not buf: break
                    f.write(buf)
    os.replace(f"{a.out_dir}/doclens.bin.tmp", f"{a.out_dir}/doclens.bin")
    os.replace(f"{a.out_dir}/emb.bin.tmp", f"{a.out_dir}/emb.bin")
    print(f"merged {a.shards} shards: {len(dl)} documents, {N} tokens ({N * DIM * 4 / 1e9:.1f} GB), "
          f"mean {N / len(dl):.1f}, max {dl.max()} tokens per document")


def cmd_queries(a):
    tok, enc, lin = build()
    texts = read_texts(a.questions, check_ids=False)
    t = tok([s.lower() for s in texts], return_tensors="pt", padding="max_length", truncation=True, max_length=QUERY_MAXLEN)
    Q = torch.cat([forward(enc, lin, t["input_ids"][i:i + 256].cuda(), t["attention_mask"][i:i + 256].cuda()).cpu()
                   for i in range(0, len(texts), 256)]).numpy().astype(np.float32)
    with open(a.out, "wb") as f:
        np.array(Q.shape, dtype=np.int32).tofile(f); Q.tofile(f)
    nz = (np.abs(Q).sum(2) > 0).sum(1)
    print(f"{len(texts)} queries -> {a.out}: shape {Q.shape}, non-padding tokens mean {nz.mean():.1f}, min {nz.min()}")


def cmd_check(a):
    """Re-encode a sample of documents WARP's way (padding="max_length" 512, one batch) and compare with emb.bin."""
    tok, enc, lin = build()
    dl = np.fromfile(f"{a.emb_dir}/doclens.bin", dtype=np.int32)[1:].astype(np.int64)
    off = np.r_[0, np.cumsum(dl)]; N, D = np.fromfile(f"{a.emb_dir}/emb.bin", dtype=np.int32, count=2)
    emb = np.memmap(f"{a.emb_dir}/emb.bin", dtype=np.float32, mode="r", offset=8, shape=(int(N), int(D)))
    M = len(dl); rng = np.random.default_rng(0)
    pick = sorted(set([0, 1, M // 2, M - 1] + rng.integers(0, M, a.docs).tolist()))
    worst = 1.0
    for i in pick:
        text = read_texts(a.collection, i, i + 1, check_ids=not a.no_id_check)[0]
        t = tok([text.lower()], return_tensors="pt", padding="max_length", truncation=True, max_length=DOC_MAXLEN)
        y = forward(enc, lin, t["input_ids"].cuda(), t["attention_mask"].cuda()).cpu()[0]
        n = int(t["attention_mask"].sum())
        if n != dl[i]:
            raise SystemExit(f"document {i}: {n} tokens WARP's way, doclens {dl[i]}")
        cos = (y[:n].numpy() * emb[off[i]:off[i + 1]]).sum(1)
        worst = min(worst, float(cos.min()))
    print(f"check: {len(pick)} documents, token counts equal, min cosine {worst:.6f}")
    if worst < 0.9999:
        raise SystemExit("MISMATCH")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("docs"); s.add_argument("collection"); s.add_argument("out")
    s.add_argument("--shard", type=int, default=0); s.add_argument("--shards", type=int, default=1)
    s.add_argument("--block", type=int, default=65536, help="documents read and length-sorted at a time")
    s.add_argument("--budget", type=int, default=65536, help="padded tokens per GPU batch")
    s.add_argument("--no-id-check", action="store_true", help="documents are in line order; ignore the id column")
    s = sub.add_parser("merge"); s.add_argument("out_dir"); s.add_argument("prefix"); s.add_argument("shards", type=int)
    s = sub.add_parser("queries"); s.add_argument("questions"); s.add_argument("out")
    s = sub.add_parser("check"); s.add_argument("collection"); s.add_argument("emb_dir"); s.add_argument("--docs", type=int, default=64)
    s.add_argument("--no-id-check", action="store_true")
    a = ap.parse_args()
    {"docs": cmd_docs, "merge": cmd_merge, "queries": cmd_queries, "check": cmd_check}[a.cmd](a)


if __name__ == "__main__":
    main()
