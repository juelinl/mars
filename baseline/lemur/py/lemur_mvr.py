#!/usr/bin/env python3
"""LEMUR (upstream/, unmodified) over precomputed token embeddings: train, ANN index, CPU search.

  lemur_mvr.py train EMB DOCLENS MODEL_DIR [--device cuda|cpu] [--learn-queries QUERIES --learn-first 1000]
                     [--epochs 100] [--final-hidden-dim 2048] [--chunk-docs 262144] [--threads T] [--seed 0]
  lemur_mvr.py ann MODEL_DIR --kind glass|hnsw|hnsw-sq8|ivf [--R 64 --L 800 --quant SQ8U] [--m 32
                   --ef-construction 800] [--nlist N] [--diag] [--threads T] [--out NAME] [--checkpoint N]
  lemur_mvr.py search EMB DOCLENS MODEL_DIR QUERIES --plan PLAN [--ann NAME] [--k 100] [--queries 1000]
                      [--first 0] [--passes 2] [--threads 1] [--workers 1] [--batch 1] [--resident]

Inputs are the raw formats of $DATA/<d>/raw/: EMB int32 N, int32 D, float32[N x D] (unit-norm token
embeddings, documents consecutive), DOCLENS int32 M, int32[M], QUERIES int32 Q, L, D, float32[Q x L x D]. LEMUR
document id = our document id = position in DOCLENS.

train (upstream Lemur, its defaults = the paper's Table 3; the corpus is np.memmap'ed, never copied):
  - the feature encoder is trained by upstream `Lemur._train_mlp` exactly as `Lemur.fit` does (8,192 sampled corpus
    documents as outputs, 100,000 sampled training tokens, 100 epochs, Adam 3e-3, batch 512, clip 0.5, one hidden
    layer 128 -> 2048, GELU). Training tokens ("learn") = corpus tokens (upstream's default) or, with
    --learn-queries, the query tokens of queries >= --learn-first (held out from evaluation);
  - document proxies W (M x 2048 float32, one OLS solution per document) are computed with upstream
    `Lemur.compute_weights` in chunks of --chunk-docs documents written to MODEL_DIR/W.npy (mmap-able), instead of
    `Lemur._fit_corpus`, which holds W on the training device (20 GB for LoTTE, beyond a 24 GB GPU with the rest)
    and saves a second copy (w.pt). The RNG is reset to the same state before every chunk so every chunk draws the
    same OLS token sample (upstream samples once per call), i.e. the result equals one upstream call.
  - MODEL_DIR/mlp.pt is upstream's save_mlp output; meta.json records sizes and timings.
ann (inner product over the rows of W):
  glass = the paper's ANNS (Appendix A): Glass (zilliztech/pyglass) HNSW, graph degree R (level-0 degree R, upper
  levels R/2), insertion-time beam width L, distances during construction on --quant codes (SQ8U = 8-bit uniform
  scalar quantization, Glass's recommended build quantizer); writes the graph (NAME.glass). The searcher is rebuilt
  at load time from W (Glass cannot save it): quantizer --search-quant (default = --quant), no refinement, then
  Searcher.optimize(); only the codes and the graph stay in memory (W is read, quantized and freed).
  faiss: hnsw = IndexHNSWFlat(M), hnsw-sq8 = IndexHNSWSQ(8 bit, M), ivf = IndexIVFFlat(nlist); level-0 degree = 2M.
  --diag applies upstream's fit_diagonal_transform / transform_weights before indexing and transform_features to
  queries (inner products preserved up to a per-query constant; upstream README recommends it for clustering).
search (CPU only; CUDA hidden): per query: upstream compute_features (mean of token features) -> candidates:
  exhaustive feats @ W.T + topk (upstream example.py), Glass (batch_search with ef) or a faiss index -> upstream MaxSim.rerank_subset_fixed
  over the float32 token embeddings (EMB memory-mapped, or read into RAM with --resident) -> top k. PLAN rows: `ID KPRIME [EF_OR_NPROBE]`.
  --threads: torch/faiss threads for features + candidate generation; upstream's reranker parallelizes over queries
  only, so with --batch 1 reranking is one thread. --batch B processes B queries per call (features, proxy GEMM,
  one rerank call with --threads threads over the B queries); each query's ms is then its batch's wall time.
  --workers W forks W processes (sharing W, the ANN index and EMB copy-on-write / via the page cache), queries
  dealt round-robin, closed loop. Output is the common search format (script/py/summarize.py):
  one {"query", "config", "pass", "ids", "ms", "stages": {}} row per query (+ "lemur_ms": per-stage ms) and one
  `[RUN] mode=lemur config=ID pass=P queries=N wall_ms=W qps=X` line per (setting, pass), settings outer.
"""
import argparse, json, os, resource, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore", message="The given NumPy array is not writable")


def rss_gib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def proc_rss():
    """Current RssAnon / RssFile of this process in GiB (Linux)."""
    d = {}
    try:
        for line in open("/proc/self/status"):
            k, v = line.split(":", 1)
            if k in ("RssAnon", "RssFile"):
                d[k] = round(int(v.split()[0]) / 2**20, 2)
    except OSError:
        pass
    return d


def load_corpus(emb, doclens, resident=False):
    n, d = (int(x) for x in np.fromfile(emb, np.int32, 2))
    if resident:  # read into anonymous memory (for memory accounting; same values)
        E = np.fromfile(emb, np.float32, n * d, offset=8).reshape(n, d)
    else:
        E = np.memmap(emb, np.float32, "r", 8, (n, d))
    lens = np.fromfile(doclens, np.int32)[1:]
    if int(lens.sum(dtype=np.int64)) != n:
        raise SystemExit(f"doclens cover {lens.sum(dtype=np.int64)} tokens, embeddings have {n}")
    return E, lens


def load_queries(path):
    Q, L, D = (int(x) for x in np.fromfile(path, np.int32, 3))
    return np.memmap(path, np.float32, "r", 12, (Q, L, D))


# ---------------------------------------------------------------- train
def cmd_train(a):
    import torch
    from lemur import Lemur
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    E, lens = load_corpus(a.emb, a.doclens)
    M = len(lens)
    train = torch.from_numpy(E)            # memmap-backed, no copy
    counts = torch.from_numpy(lens)
    lem = Lemur(index=a.model_dir, device=a.device)
    if a.learn_queries:
        qs = load_queries(a.learn_queries)
        held = np.ascontiguousarray(qs[a.learn_first:]).reshape(-1, qs.shape[2])
        learn = torch.from_numpy(held)
        learn_counts = torch.from_numpy(np.full(qs.shape[0] - a.learn_first, qs.shape[1], np.int32))
        learn_desc = f"query tokens of queries {a.learn_first}..{qs.shape[0] - 1} ({held.shape[0]} tokens)"
        if os.path.exists(a.learn_queries + ".json"):  # written by colbert_encode.py train-set
            enc = json.load(open(a.learn_queries + ".json"))
            learn_desc = (f"{held.shape[0]} tokens = {qs.shape[0] - a.learn_first} sampled corpus passages encoded "
                          f"with the ColBERTv2 query encoder ({a.learn_queries}, seed {enc.get('seed')})")
    else:
        learn, learn_counts = train, counts
        learn_desc = f"corpus tokens ({train.shape[0]})"
    # what Lemur.fit sets before training (fit's validate_pair checks dtypes; ours are float32 / int32)
    lem.train, lem.train_counts, lem.learn, lem.learn_counts = train, counts, learn, learn_counts
    lem.test = lem.test_counts = None
    t0 = time.time()
    lem._train_mlp(lr=a.lr, epochs=a.epochs, hidden_dim=512, final_hidden_dim=a.final_hidden_dim, num_layers=1,
                   activation="gelu", train_subset_size=a.train_subset_size, learn_subset_size=a.learn_subset_size,
                   batch_size=512, grad_clip=0.5, verbose=a.verbose)   # fit()'s defaults; saves mlp.pt
    t_mlp = time.time() - t0
    gpu_peak = torch.cuda.max_memory_allocated() / 2**30 if lem.device.type == "cuda" else 0

    # W in chunks, same OLS sample in every chunk
    from numpy.lib.format import open_memmap
    dprime = lem.final_hidden_dim
    W = open_memmap(os.path.join(a.model_dir, "W.npy"), "w+", np.float32, (M, dprime))
    off = np.r_[0, np.cumsum(lens, dtype=np.int64)]
    rng_state = torch.get_rng_state()
    t1 = time.time()
    for s in range(0, M, a.chunk_docs):
        e = min(M, s + a.chunk_docs)
        torch.set_rng_state(rng_state)
        w = lem.compute_weights(train[off[s]:off[e]], counts[s:e], sample_size=a.ols_sample_size, verbose=False)
        W[s:e] = w.cpu().numpy()
        print(json.dumps({"W_docs_done": e, "of": M, "s": round(time.time() - t1, 1)}), flush=True)
    W.flush()
    t_w = time.time() - t1
    if lem.device.type == "cuda":
        gpu_peak = max(gpu_peak, torch.cuda.max_memory_allocated() / 2**30)
    meta = {"documents": M, "tokens": int(off[-1]), "dim": int(E.shape[1]), "dprime": dprime,
            "learn": learn_desc, "device": a.device, "epochs": a.epochs, "seed": a.seed,
            "train_subset_size": a.train_subset_size, "learn_subset_size": a.learn_subset_size,
            "ols_sample_size": a.ols_sample_size, "chunk_docs": a.chunk_docs,
            "mlp_s": round(t_mlp, 1), "W_s": round(t_w, 1), "peak_rss_gib": rss_gib(),
            "gpu_peak_alloc_gib": round(gpu_peak, 2), "W_bytes": int(W.nbytes),
            "mlp_bytes": os.path.getsize(os.path.join(a.model_dir, "mlp.pt")),
            "output_mean": float(lem.mean), "output_std": float(lem.std)}
    json.dump(meta, open(os.path.join(a.model_dir, "meta.json"), "w"), indent=1)
    print(json.dumps(meta), flush=True)


# ---------------------------------------------------------------- ann
def cmd_ann(a):
    W = np.load(os.path.join(a.model_dir, "W.npy"), mmap_mode="r")
    M, dp = W.shape
    if a.kind == "glass":
        return ann_glass(a, W)
    import faiss, torch
    from lemur import Lemur
    faiss.omp_set_num_threads(a.threads)
    torch.set_num_threads(a.threads)
    X = np.ascontiguousarray(W)
    extra = {}
    if a.diag:
        lem = Lemur(device="cpu")
        mean, scale = lem.fit_diagonal_transform(torch.from_numpy(X))
        X = lem.transform_weights(torch.from_numpy(X), mean=mean, scale=scale).numpy()
        np.save(os.path.join(a.model_dir, f"{a.out}.scale.npy"), scale.numpy())
        extra["diag"] = True
    t = time.time()
    if a.kind in ("hnsw", "hnsw-sq8"):
        # --checkpoint N: write the partial index every N batches and resume from it (same batches, same order)
        part = os.path.join(a.model_dir, f"{a.out}.partial")
        done_s = 0.0
        if a.checkpoint and os.path.exists(part + ".json"):
            idx = faiss.read_index(part + ".faiss")
            done_s = json.load(open(part + ".json"))["s"]
            print(json.dumps({"resumed_at": idx.ntotal, "s_before": done_s}), flush=True)
        else:
            idx = (faiss.IndexHNSWFlat(dp, a.m, faiss.METRIC_INNER_PRODUCT) if a.kind == "hnsw" else
                   faiss.IndexHNSWSQ(dp, faiss.ScalarQuantizer.QT_8bit, a.m, faiss.METRIC_INNER_PRODUCT))
            if a.kind == "hnsw-sq8":
                idx.train(X)
        idx.hnsw.efConstruction = a.ef_construction
        for i, s in enumerate(range(idx.ntotal, M, 1 << 18)):
            idx.add(X[s:s + (1 << 18)])
            el = done_s + time.time() - t
            print(json.dumps({"added": min(M, s + (1 << 18)), "s": round(el, 1)}), flush=True)
            if a.checkpoint and (i + 1) % a.checkpoint == 0 and idx.ntotal < M:
                faiss.write_index(idx, part + ".faiss")
                json.dump({"ntotal": idx.ntotal, "s": el}, open(part + ".json", "w"))
        for f in (part + ".faiss", part + ".json"):
            if os.path.exists(f):
                os.remove(f)
        t -= done_s  # build_s = total add time over all runs (checkpoint writes excluded only before a resume)
        extra.update(m=a.m, ef_construction=a.ef_construction)
    elif a.kind == "ivf":
        nlist = a.nlist or 1 << int(np.log2(4 * np.sqrt(M)))
        q = faiss.IndexFlatIP(dp)
        idx = faiss.IndexIVFFlat(q, dp, nlist, faiss.METRIC_INNER_PRODUCT)
        rs = np.random.default_rng(0).choice(M, min(M, 256 * nlist), replace=False)
        idx.train(X[np.sort(rs)])
        idx.add(X)
        extra.update(nlist=nlist)
    else:
        raise SystemExit(a.kind)
    build_s = time.time() - t
    path = os.path.join(a.model_dir, f"{a.out}.faiss")
    faiss.write_index(idx, path)
    info = {"kind": a.kind, "documents": M, "dprime": dp, "build_s": round(build_s, 1), "threads": a.threads,
            "index_bytes": os.path.getsize(path), "peak_rss_gib": rss_gib(), **extra}
    json.dump(info, open(os.path.join(a.model_dir, f"{a.out}.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


def read_w(W):
    """W (np.load mmap) read into anonymous memory with large sequential reads: page-faulting a memmap over a
    network file system ran at ~1 MB/s, a plain read runs at the file system's streaming rate."""
    X = np.empty(W.shape, np.float32)
    with open(W.filename, "rb") as f:
        f.seek(W.offset)
        f.readinto(memoryview(X).cast("B"))
    return X


def ann_glass(a, W):
    import glass
    glass.set_num_threads(a.threads)
    M, dp = W.shape
    t = time.time()
    X = read_w(W)
    read_s = time.time() - t
    t = time.time()
    idx = glass.Index(index_type="HNSW", metric="IP", quant=a.quant, R=a.R, L=a.L)
    g = idx.build(X)  # quantizes X, then builds the graph on the codes
    build_s = time.time() - t
    path = os.path.join(a.model_dir, f"{a.out}.glass")
    g.save(path)
    info = {"kind": "glass", "index_type": "HNSW", "metric": "IP", "quant": a.quant, "R": a.R, "L": a.L,
            "documents": M, "dprime": dp, "read_W_s": round(read_s, 1), "build_s": round(build_s, 1),
            "glass_construction_s": round(idx.get_construction_time(), 1), "threads": a.threads,
            "index_bytes": os.path.getsize(path), "peak_rss_gib": rss_gib(),
            "note": "index file = graph only; the searcher re-quantizes W at load time"}
    json.dump(info, open(os.path.join(a.model_dir, f"{a.out}.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


# ---------------------------------------------------------------- search
def read_plan(path):
    rows = []
    for line in open(path):
        if line.strip() and not line.startswith("#"):
            p = line.split()
            rows.append((p[0], int(p[1]), int(p[2]) if len(p) > 2 else 0))
    return rows


class Engine:
    """Everything loaded before the workers fork (shared copy-on-write / page cache)."""

    def __init__(self, a):
        import torch
        from lemur import Lemur
        from lemur.maxsim import MaxSim
        self.lens = np.fromfile(a.doclens, np.int32)[1:]
        self.lem = Lemur(index=a.model_dir, device="cpu")
        self.lem.load_mlp()
        W = np.load(os.path.join(a.model_dir, "W.npy"), mmap_mode="r")
        if len(W) != len(self.lens):
            raise SystemExit("W and doclens disagree")
        self.index = self.scale = self.glass = None
        self.load_ms = {}
        if a.ann and os.path.exists(os.path.join(a.model_dir, f"{a.ann}.glass")):
            import glass
            info = json.load(open(os.path.join(a.model_dir, f"{a.ann}.json")))
            t = time.time()
            graph = glass.Graph(os.path.join(a.model_dir, f"{a.ann}.glass"))
            X = read_w(W)
            self.load_ms["read_W"] = round((time.time() - t) * 1e3)
            t = time.time()
            self.glass = glass.Searcher(graph=graph, data=X, metric="IP", quantizer=a.search_quant or info["quant"])
            del X  # only the searcher's codes + graph stay resident
            self.load_ms["glass_searcher"] = round((time.time() - t) * 1e3)
            t = time.time()
            self.glass.optimize(a.threads)
            self.load_ms["glass_optimize"] = round((time.time() - t) * 1e3)
            self.W = None
        elif a.ann:
            import faiss
            self.index = faiss.read_index(os.path.join(a.model_dir, f"{a.ann}.faiss"))
            sp = os.path.join(a.model_dir, f"{a.ann}.scale.npy")
            self.scale = torch.from_numpy(np.load(sp)) if os.path.exists(sp) else None
            self.W = None
        else:
            self.W = torch.from_numpy(np.ascontiguousarray(W))  # resident copy for exhaustive scoring
        self.load_ms["ann_rss"] = proc_rss()
        # token store last (after Glass has read and released W, so W's pages and the store do not add up)
        t = time.time()
        self.E, self.lens = load_corpus(a.emb, a.doclens, a.resident)
        self.load_ms["token_store"] = round((time.time() - t) * 1e3)
        self.ms = MaxSim(self.E, self.lens)  # keeps raw pointers into self.E: self.E must stay alive

    def configure(self, param):
        if self.glass is not None:
            self.glass.set_ef(param)
            return
        if self.index is None:
            return
        import faiss
        ix = faiss.downcast_index(self.index)
        if hasattr(ix, "hnsw"):
            ix.hnsw.efSearch = param
        elif hasattr(ix, "nprobe"):
            ix.nprobe = param

    def search(self, Qb, kprime, k, threads):
        """Qb: (B, L, D) float32 contiguous. Returns ids (B x k lists) and stage ms."""
        import torch
        t0 = time.perf_counter()
        feats = self.lem.compute_features(torch.from_numpy(Qb))          # (B, d')
        t1 = time.perf_counter()
        if self.glass is not None:
            I, _ = self.glass.batch_search(np.ascontiguousarray(feats.numpy(), np.float32), kprime, threads)
            cand = np.ascontiguousarray(I, np.int32)
        elif self.index is None:
            cand = torch.topk(feats @ self.W.T, kprime, dim=1).indices.numpy().astype(np.int32)
        else:
            f = self.lem.transform_features(feats, self.scale) if self.scale is not None else feats
            _, I = self.index.search(np.ascontiguousarray(f.numpy()), kprime)
            cand = I.astype(np.int32)
        t2 = time.perf_counter()
        if (cand < 0).any() or (cand >= len(self.lens)).any():  # faiss pads with -1 when it finds fewer: rerank row by row without them
            res = []
            for b in range(len(Qb)):
                c = cand[b][(cand[b] >= 0) & (cand[b] < len(self.lens))][None]
                res.append(self.ms.rerank_subset_fixed(Qb[b:b + 1], k, np.ascontiguousarray(c), 1)[0])
            res = np.stack([np.pad(r, (0, k - len(r)), constant_values=-1) for r in res])
        else:
            res = self.ms.rerank_subset_fixed(Qb, k, cand, threads)
        t3 = time.perf_counter()
        ids = [[int(x) for x in r if x >= 0] for r in res]
        return ids, {"features": (t1 - t0) * 1e3, "candidates": (t2 - t1) * 1e3, "rerank": (t3 - t2) * 1e3}



def start_barrier(prefix, w, workers):
    """Start barrier: wait until every worker is forked and loaded, so all start timing together.
    Without it, workers forked one at a time from a large process (or loading their own index) started seconds apart,
    and each pass, timed from the earliest start to the latest end, included that lag."""
    open(f"{prefix}.ready{w}", "w").close()
    while sum(os.path.exists(f"{prefix}.ready{i}") for i in range(workers)) < workers:
        time.sleep(0.005)

def worker(a, eng, w, plan, out_path):
    import torch
    torch.set_num_threads(a.threads)
    if eng.index is not None:
        import faiss
        faiss.omp_set_num_threads(a.threads)
    qs = load_queries(a.queries_file)
    mine = [q for q in range(a.first, min(a.first + a.queries, len(qs))) if (q - a.first) % a.workers == w]
    start_barrier(a.out_prefix, w, a.workers)
    with open(out_path, "w") as out:
        for sid, kprime, param in plan:
            eng.configure(param)
            for p in range(a.passes):
                out.write(json.dumps({"sync": [sid, p, time.time()]}) + "\n")
                for i in range(0, len(mine), a.batch):
                    qb = mine[i:i + a.batch]
                    Qb = np.ascontiguousarray(qs[qb[0]:qb[-1] + 1] if len(qb) == qb[-1] - qb[0] + 1 else qs[qb])
                    t = time.perf_counter()
                    ids, st = eng.search(Qb, kprime, a.k, a.threads)
                    ms = (time.perf_counter() - t) * 1e3
                    for q, r in zip(qb, ids):
                        out.write(json.dumps({"query": q, "config": sid, "pass": p, "ids": r, "ms": round(ms, 3),
                                              "stages": {}, "lemur_ms": {s: round(v, 3) for s, v in st.items()}})
                                  + "\n")
                out.write(json.dumps({"done": [sid, p, time.time()]}) + "\n")
                out.flush()
        out.write(json.dumps({"worker": w, "peak_rss_gib": rss_gib()}) + "\n")


def cmd_search(a):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    plan = read_plan(a.plan)
    t = time.time()
    eng = Engine(a)
    load_s, load_rss = time.time() - t, rss_gib()
    eng.load_ms["loaded_rss"] = proc_rss()
    tmp = [f"{a.out_prefix}.w{w}.jsonl" for w in range(a.workers)]
    for w in range(a.workers):  # stale start-barrier marks from an earlier run with this prefix
        if os.path.exists(f"{a.out_prefix}.ready{w}"):
            os.remove(f"{a.out_prefix}.ready{w}")
    if a.workers == 1:
        worker(a, eng, 0, plan, tmp[0])
    else:
        pids = []
        for w in range(a.workers):
            pid = os.fork()
            if pid == 0:
                try:
                    worker(a, eng, w, plan, tmp[w]); os._exit(0)
                except BaseException as e:
                    print(f"worker {w} failed: {e!r}", file=sys.stderr, flush=True); os._exit(1)
            pids.append(pid)
        if not all(os.waitpid(p, 0)[1] == 0 for p in pids):
            raise SystemExit("a search worker failed")
    for w in range(a.workers):
        if os.path.exists(f"{a.out_prefix}.ready{w}"):
            os.remove(f"{a.out_prefix}.ready{w}")
    start, end, rows, meta = {}, {}, {}, []
    for f in tmp:
        for line in open(f):
            r = json.loads(line)
            if "sync" in r:
                k = tuple(r["sync"][:2]); start[k] = min(start.get(k, r["sync"][2]), r["sync"][2])
            elif "done" in r:
                k = tuple(r["done"][:2]); end[k] = max(end.get(k, 0), r["done"][2])
            elif "query" in r:
                rows.setdefault((r["config"], r["pass"]), []).append(r)
            else:
                meta.append(r)
    print(json.dumps({"config": {"engine": "lemur", "upstream": "ejaasaari/lemur@e892aeb", "model": a.model_dir,
                                 "ann": a.ann or "exhaustive", "workers": a.workers, "threads": a.threads,
                                 "batch": a.batch, "resident": a.resident, "k": a.k, "queries": a.queries, "first": a.first,
                                 "passes": a.passes, "load_s": round(load_s, 1), "rss_after_load_gib": load_rss,
                                 "load_ms": eng.load_ms, "search_quant": a.search_quant}}))
    for m in meta:
        print("[WORKER] " + json.dumps(m))
    for sid, *_ in plan:
        for p in range(a.passes):
            rs = sorted(rows[(sid, p)], key=lambda r: r["query"])
            for r in rs:
                print(json.dumps(r))
            wall = (end[(sid, p)] - start[(sid, p)]) * 1e3
            print(f"[RUN] mode=lemur config={sid} pass={p} queries={len(rs)} wall_ms={wall:.1f} "
                  f"qps={1e3 * len(rs) / wall:.2f}", flush=True)
    for f in tmp:
        os.remove(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("emb"); t.add_argument("doclens"); t.add_argument("model_dir")
    t.add_argument("--device", default="cuda"); t.add_argument("--threads", type=int, default=os.cpu_count())
    t.add_argument("--learn-queries"); t.add_argument("--learn-first", type=int, default=1000)
    t.add_argument("--epochs", type=int, default=100); t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--final-hidden-dim", type=int, default=2048)
    t.add_argument("--train-subset-size", type=int, default=8192)
    t.add_argument("--learn-subset-size", type=int, default=100000)
    t.add_argument("--ols-sample-size", type=int, default=16384)
    t.add_argument("--chunk-docs", type=int, default=1 << 18); t.add_argument("--seed", type=int, default=0)
    t.add_argument("--verbose", action="store_true")
    n = sub.add_parser("ann")
    n.add_argument("model_dir"); n.add_argument("--kind", required=True, choices=["glass", "hnsw", "hnsw-sq8", "ivf"])
    n.add_argument("--R", type=int, default=64); n.add_argument("--L", type=int, default=800)
    n.add_argument("--quant", default="SQ8U")
    n.add_argument("--m", type=int, default=32); n.add_argument("--ef-construction", type=int, default=800)
    n.add_argument("--nlist", type=int, default=0); n.add_argument("--diag", action="store_true")
    n.add_argument("--threads", type=int, default=os.cpu_count()); n.add_argument("--out")
    n.add_argument("--checkpoint", type=int, default=0)
    s = sub.add_parser("search")
    s.add_argument("emb"); s.add_argument("doclens"); s.add_argument("model_dir"); s.add_argument("queries_file")
    s.add_argument("--plan", required=True); s.add_argument("--ann")
    s.add_argument("--search-quant", default="", help="Glass searcher quantizer (default: the build quantizer)")
    s.add_argument("--queries", type=int, default=1000); s.add_argument("--first", type=int, default=0)
    s.add_argument("--passes", type=int, default=2); s.add_argument("--k", type=int, default=100)
    s.add_argument("--threads", type=int, default=1); s.add_argument("--workers", type=int, default=1)
    s.add_argument("--batch", type=int, default=1)
    s.add_argument("--resident", action="store_true")
    s.add_argument("--out-prefix", default=f"/tmp/lemur-{os.getpid()}")
    a = ap.parse_args()
    if a.cmd == "ann" and not a.out:
        a.out = a.kind + ("-diag" if a.diag else "")
    {"train": cmd_train, "ann": cmd_ann, "search": cmd_search}[a.cmd](a)


if __name__ == "__main__":
    main()
