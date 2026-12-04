#!/usr/bin/env python3
"""PLAID (the ColBERTv2 engine in upstream/, unmodified) over precomputed token embeddings.

  plaid_mvr.py index EMB DOCLENS INDEX_ROOT NAME --nbits {1,2,4,8} [--kmeans-niters 4] [--threads N]
  plaid_mvr.py search INDEX_DIR QUERIES --plan PLAN [--queries 1000] [--first 0] [--passes 2] [--k 100]
                      [--workers 1] [--threads 8] [--mmap] [--share] [--out-prefix P]

Inputs: EMB int32 N, int32 D, then N x D token embeddings (unit norm, each document's rows consecutive, documents in
id order) as float32 (emb.bin) or float16 (emb.f16.bin, whose values widen exactly to emb.bin's), or an N x D float32
or float16 .npy array (emb.npy: the larger corpora, beyond 2^31 tokens); DOCLENS int32 M,
int32[M]; QUERIES int32 Q, L, D, float32[Q x L x D].

Adapter (all in this file; upstream/ is not modified):
  - the collection is the document ids ("0" .. "M-1"), so passage ids equal our document ids;
  - PrecomputedEncoder replaces colbert.indexing.CollectionEncoder: encode_passages returns the documents' rows of
    EMB (float32) and their lengths instead of running the text encoder;
  - the model checkpoint is never loaded (Checkpoint is a stub in the indexer and the searcher; HF_HUB_OFFLINE);
    the CPU segmented_maxsim extension its constructor would load is loaded directly (the same upstream call);
  - index: the number of centroids comes from the exact token count N, 2^floor(log2(16 sqrt(N))), as in the
    paper's indexes (upstream estimates N from its k-means sample; plan.json records N and N / M either way);
  - queries are the given L x D embeddings, passed to Searcher.dense_search (no query encoder).
Everything else (sampling, k-means, residual compression, IVF, the PLAID search stages) is upstream's. The index is
built with one rank in-process (avoid_fork_if_possible) on CPU.

PLAN rows: ID NCELLS CENTROID_SCORE_THRESHOLD NDOCS (upstream's search knobs; its k=100 default is 2 0.45 1024).
Search output (script/py/summarize.py scores it): one '{"query": ...}' JSON row per query (ids, ms = search-only
wall time of the query) and one '[RUN] ... qps=' line per (setting, pass), settings outer. --workers W runs W
processes of --threads T each (each loads the index; with --mmap they share it through the page cache; with --share
the parent loads it once and forks them), queries dealt round-robin, closed loop.
"""
import argparse, json, os, resource, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np

EMB = OFF = LENS = None


class PrecomputedEncoder:
    """Stands in for colbert.indexing.collection_encoder.CollectionEncoder: rows of EMB instead of the model."""

    def __init__(self, config, checkpoint):
        self.config = config

    def encode_passages(self, passages):
        import torch
        if len(passages) == 0:
            return None, None
        ids = np.fromiter((int(p) for p in passages), np.int64, len(passages))
        if np.all(np.diff(ids) == 1):  # an indexing chunk: one contiguous slice
            rows = np.asarray(EMB[OFF[ids[0]]:OFF[ids[-1] + 1]])
        else:  # the k-means sample: scattered documents
            rows = np.concatenate([EMB[OFF[i]:OFF[i + 1]] for i in ids])
        return torch.from_numpy(np.ascontiguousarray(rows, dtype=np.float32)), LENS[ids].tolist()


def stub_checkpoint(*args, **kwargs):
    return None


def patch():
    import colbert.indexing.collection_indexer as ci
    import colbert.indexer as ix
    import colbert.searcher as cs
    ci.Checkpoint = stub_checkpoint
    ci.CollectionEncoder = PrecomputedEncoder
    cs.Checkpoint = stub_checkpoint
    # the model's constructor loads the CPU segmented_maxsim extension that search scoring uses; with the model
    # stubbed, load it here (same upstream call)
    from colbert.modeling.colbert import ColBERT
    ColBERT.try_load_torch_extensions(use_gpu=False)
    return ix, cs


def load_collection(emb, doclens):
    global EMB, OFF, LENS
    if emb.endswith(".npy"):  # N x D float32 or float16, no int32 header (dataset/README.md)
        EMB = np.load(emb, mmap_mode="r"); n, d = EMB.shape
        return finish_collection(doclens, n, d)
    n, d = (int(x) for x in np.fromfile(emb, np.int32, 2))
    payload = os.path.getsize(emb) - 8  # float32 rows, or their float16 copy (read as float32 by the encoder)
    dtype = {4 * n * d: np.float32, 2 * n * d: np.float16}.get(payload)
    if dtype is None:
        raise SystemExit(f"{emb}: {payload} bytes after the header are neither float32 nor float16 [{n} x {d}]")
    EMB = np.memmap(emb, dtype, "r", 8, (n, d))
    return finish_collection(doclens, n, d)


def finish_collection(doclens, n, d):
    global OFF, LENS
    LENS = np.fromfile(doclens, np.int32)[1:].astype(np.int64)
    OFF = np.r_[0, np.cumsum(LENS)]
    if OFF[-1] != n:
        raise SystemExit(f"doclens cover {OFF[-1]} tokens, embeddings have {n}")
    return d


def cmd_index(a):
    import torch
    torch.set_num_threads(a.threads)
    dim = load_collection(a.emb, a.doclens)
    ix, _ = patch()
    # the number of centroids from the exact token count, as the paper's indexes: upstream sets
    # num_partitions = 2^floor(log2(16 sqrt(M * avg_doclen_est))) with avg_doclen_est from its k-means sample
    import colbert.indexing.collection_indexer as ci
    sample = ci.CollectionIndexer._sample_embeddings

    def sample_embeddings(self, sampled_pids):
        sample(self, sampled_pids)  # encodes and saves the k-means sample (upstream)
        self.avg_doclen_est = int(OFF[-1]) / len(LENS)
        return self.avg_doclen_est
    ci.CollectionIndexer._sample_embeddings = sample_embeddings
    from colbert.infra import Run, RunConfig, ColBERTConfig
    t0 = time.time()
    # index_root in the run context too: the launcher merges the run context's config over the indexer's, and the
    # context's default (None) would send the index to ROOT/mvr/indexes/NAME
    with Run().context(RunConfig(nranks=1, experiment="mvr", root=a.index_root, index_root=a.index_root,
                                 avoid_fork_if_possible=True)):
        config = ColBERTConfig(nbits=a.nbits, dim=dim, kmeans_niters=a.kmeans_niters, checkpoint="precomputed",
                               index_root=a.index_root)
        indexer = ix.Indexer(checkpoint="precomputed", config=config)
        path = indexer.index(name=a.name, collection=[str(i) for i in range(len(LENS))], overwrite=True)
    if not os.path.exists(os.path.join(path, "metadata.json")):
        raise SystemExit(f"no index at {path}")
    ru = resource.getrusage(resource.RUSAGE_SELF)
    size = sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))
    print(json.dumps({"index": path, "documents": int(len(LENS)), "tokens": int(OFF[-1]), "nbits": a.nbits,
                      "seconds": round(time.time() - t0, 1), "peak_rss_gib": round(ru.ru_maxrss / 2**20, 2),
                      "index_bytes": size}), flush=True)


def read_plan(path):
    rows = []
    for line in open(path):
        if line.strip() and not line.startswith("#"):
            i, nc, th, nd = line.split()
            rows.append((i, int(nc), float(th), int(nd)))
    return rows


def load_searcher(a):
    """Upstream Searcher over the index (load time in seconds)."""
    _, cs = patch()
    from colbert.infra import Run, RunConfig, ColBERTConfig
    t = time.time()
    root, name = os.path.split(os.path.abspath(a.index_dir))  # the directory holding metadata.json
    with Run().context(RunConfig(nranks=1, experiment="mvr", root=root)):
        # checkpoint and collection: placeholders (indexes built elsewhere may record None, which upstream cannot
        # parse). The checkpoint resolves to no config and the stub loads nothing; the collection only maps results
        # to passage text, which dense_search never reads.
        s = cs.Searcher(index=name, index_root=root, checkpoint="precomputed", collection=["unused"],
                        config=ColBERTConfig(load_index_with_mmap=a.mmap, index_root=root), verbose=0)
    return s, time.time() - t



def start_barrier(prefix, w, workers):
    """Start barrier: wait until every worker is forked and loaded, so all start timing together.
    Without it, workers forked one at a time from a large process (or loading their own index) started seconds apart,
    and each pass, timed from the earliest start to the latest end, included that lag."""
    open(f"{prefix}.ready{w}", "w").close()
    while sum(os.path.exists(f"{prefix}.ready{i}") for i in range(workers)) < workers:
        time.sleep(0.005)

def worker(a, w, plan, out_path, s=None, load_s=None):
    """Serve this worker's queries (q - first) % W == w, closed loop. s given (--share): the index the parent loaded
    before forking, shared copy-on-write (search only reads it)."""
    import torch
    torch.set_num_threads(a.threads)
    qh = np.fromfile(a.queries_file, np.int32, 3)
    nq_all, L, D = (int(x) for x in qh)
    qs = np.memmap(a.queries_file, np.float32, "r", 12, (nq_all, L, D))
    mine = [q for q in range(a.first, min(a.first + a.queries, nq_all)) if (q - a.first) % a.workers == w]
    if s is None:
        s, load_s = load_searcher(a)
    start_barrier(a.out_prefix, w, a.workers)
    with open(out_path, "w") as out:
        out.write(json.dumps({"worker": w, "load_s": round(load_s, 2),
                              "rss_after_load_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}) + "\n")
        for sid, nc, th, nd in plan:
            s.configure(ncells=nc, centroid_score_threshold=th, ndocs=nd)
            for p in range(a.passes):
                out.write(json.dumps({"sync": [sid, p, time.time()]}) + "\n")
                for q in mine:
                    Q = torch.from_numpy(np.ascontiguousarray(qs[q])).unsqueeze(0)
                    t = time.perf_counter()
                    pids, _, scores = s.dense_search(Q, k=a.k)
                    ms = (time.perf_counter() - t) * 1e3
                    out.write(json.dumps({"query": q, "config": sid, "pass": p, "ids": [int(x) for x in pids],
                                          "scores": [round(float(x), 4) for x in scores], "ms": round(ms, 3),
                                          "stages": {}}) + "\n")
                out.write(json.dumps({"done": [sid, p, time.time()]}) + "\n")
                out.flush()
        out.write(json.dumps({"peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}) + "\n")


def cmd_search(a):
    plan = read_plan(a.plan)
    tmp = [f"{a.out_prefix}.w{w}.jsonl" for w in range(a.workers)]
    for w in range(a.workers):  # stale start-barrier marks from an earlier run with this prefix
        if os.path.exists(f"{a.out_prefix}.ready{w}"):
            os.remove(f"{a.out_prefix}.ready{w}")
    pids = []
    s = load_s = None
    if a.share:
        # load once in the parent, then fork: the workers share the index pages copy-on-write. The parent runs with
        # one intra-op thread (OMP_NUM_THREADS=1 set before torch is imported, in main) so no OpenMP thread pool exists
        # at fork time (GNU OpenMP is not fork-safe once its pool has started); each worker then sets --threads.
        import torch
        torch.set_num_threads(1)
        s, load_s = load_searcher(a)
    for w in range(a.workers):  # without --share: fork before any torch work in the parent; each worker loads
        pid = os.fork()
        if pid == 0:
            try:
                worker(a, w, plan, tmp[w], s, load_s)
                os._exit(0)
            except BaseException as e:
                print(f"worker {w} failed: {e!r}", file=sys.stderr, flush=True)
                os._exit(1)
        pids.append(pid)
    ok = all(os.waitpid(p, 0)[1] == 0 for p in pids)
    if not ok:
        raise SystemExit("a search worker failed")
    # merge: per (setting, pass), wall = earliest start to latest end across workers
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
    print(json.dumps({"config": {"engine": "plaid", "upstream": "stanford-futuredata/ColBERT@cc4f3dc",
                                 "workers": a.workers, "threads": a.threads, "mmap": a.mmap, "share": a.share, "k": a.k,
                                 "queries": a.queries, "first": a.first, "passes": a.passes}}))
    for m in meta:
        print("[WORKER] " + json.dumps(m))
    for sid, *_ in plan:
        for p in range(a.passes):
            rs = sorted(rows[(sid, p)], key=lambda r: r["query"])
            for r in rs:
                print(json.dumps(r))
            wall = (end[(sid, p)] - start[(sid, p)]) * 1e3
            print(f"[RUN] mode=plaid config={sid} pass={p} queries={len(rs)} wall_ms={wall:.1f} "
                  f"qps={1e3 * len(rs) / wall:.2f}", flush=True)
    for f in tmp:
        os.remove(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("index")
    i.add_argument("emb"); i.add_argument("doclens"); i.add_argument("index_root"); i.add_argument("name")
    i.add_argument("--nbits", type=int, required=True, choices=(1, 2, 4, 8))
    i.add_argument("--kmeans-niters", type=int, default=4)
    i.add_argument("--threads", type=int, default=os.cpu_count())
    s = sub.add_parser("search")
    s.add_argument("index_dir"); s.add_argument("queries_file")
    s.add_argument("--plan", required=True); s.add_argument("--queries", type=int, default=1000)
    s.add_argument("--first", type=int, default=0); s.add_argument("--passes", type=int, default=2)
    s.add_argument("--k", type=int, default=100); s.add_argument("--workers", type=int, default=1)
    s.add_argument("--threads", type=int, default=8); s.add_argument("--mmap", action="store_true")
    s.add_argument("--share", action="store_true", help="load the index once in the parent, then fork the workers "
                   "(one copy shared copy-on-write instead of one per worker)")
    s.add_argument("--out-prefix", default=f"/tmp/plaid-{os.getpid()}")
    a = ap.parse_args()
    if a.cmd == "search" and a.share:
        os.environ["OMP_NUM_THREADS"] = "1"   # before torch is imported: the parent must not start an OpenMP pool
    cmd_index(a) if a.cmd == "index" else cmd_search(a)


if __name__ == "__main__":
    main()
