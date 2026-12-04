#!/usr/bin/env python3
"""WARP (jlscheerer/xtr-warp, in ../upstream/, unmodified) over precomputed token embeddings.

  warp_mvr.py index EMB DOCLENS INDEX_ROOT NAME [--nbits 4]   # WARP's own indexer on precomputed XTR embeddings
  warp_mvr.py repack INDEX                     # finish an `index` whose conversion stopped after saving the compaction
  warp_mvr.py search WARP_INDEX QUERIES --plan PLAN [--queries 1000] [--first 0] [--passes 2] [--k 100]
                     [--workers 1] [--threads 1] [--out-prefix P]
  warp_mvr.py convert PLAID_INDEX OUT          # a 4-bit PLAID index over ColBERTv2 embeddings -> WARP (not in Table 5)

Inputs: EMB int32 N, int32 D, then N x D float32 token embeddings (documents in id order); DOCLENS int32 M, int32[M];
QUERIES int32 Q, L, D, float32[Q x L x D] (dataset/README.md). For XTR they come from py/xtr_encode.py.

WARP (Scheerer et al., SIGIR 2025) was designed for XTR, and the paper's Table 5 runs it in that setting: on the
embeddings of its own encoder (google/xtr-base-en) and an index built by its own indexer.

index (WARP's setting, as its paper builds indexes): upstream's indexer (warp.Indexer, the collection indexer of
upstream's utils.py index) with checkpoint google/xtr-base-en, doc_maxlen 512, query_maxlen 32, nbits 4 and its
defaults (spherical faiss k-means, 4 iterations, 2^floor(log2(16 sqrt(N))) centroids, float32 sample and residuals),
then upstream's convert_index (its last step lean, below), into INDEX_ROOT/NAME. The only change: a
PrecomputedEncoder stands in for the collection encoder, returning the documents' rows of EMB (the XTR token
embeddings of py/xtr_encode.py, identical to upstream's XTRCheckpoint.docFromText) instead of running the model; the
checkpoint is never loaded. One rank, in-process; k-means and compression on the GPU when one is visible (as upstream).

Adapter (all in this file; upstream/ is not modified):
  - index: upstream's convert_index ends by repacking the compacted residuals with whole-tensor int64 temporaries
    (about 12x the 4-bit residuals: >250 GB on XTR LoTTE). The repacking maps every residual byte to one byte
    through upstream's own tables, so it runs here as that 256-entry table applied in chunks, in place, checked
    against upstream's expression on a sample of the residual rows; the output file is identical. The rest of
    convert_index runs unmodified (stopped at its "> Repacking residuals" message). `repack` runs only this step, on
    an index whose residuals.compacted.pt was saved.
  - search: no model is loaded; the given L x D query embeddings go straight to the engine's scorer, chosen as
    upstream's Searcher does: IndexScorerWARP with one thread, ParallelIndexScorerWARP (fused decompression +
    merge, upstream's default) with more. Plan rows set the scorer's nprobe, t' and bound on the loaded index.
  - convert (WARP on ColBERTv2, measured for the paper's text but not in a table): upstream's
    warp.engine.utils.index_converter.convert_index asserts the XTR checkpoint name and XTR's query/document lengths
    in plan.json. Those fields do not enter the conversion (it reads the centroids, buckets, IVF, codes, residuals and
    document lengths), so it runs on a view of the PLAID index: every file symlinked, plan.json rewritten with the
    values it asserts. It also asserts len(ivf) == sum(ivf_lengths), while the paper's PLAID indexes store the IVF
    followed by zero padding (PLAID reads it as a strided tensor and ignores it): the view gets ivf.pid.pt with the
    padding cut, after checking it is all zeros. The PLAID index is not changed.
PLAN rows: ID NPROBE T_PRIME BOUND (T_PRIME 0: upstream's default policy for this index size; BOUND 128 default), or
the ID alone when it is named n<NPROBE>-t<T_PRIME>-b<BOUND> (T_PRIME as 100k = 100,000, or def = 0), e.g.
n32-t100k-b256 = 32 100000 256.
Output (script/py/summarize.py scores it): one '{"query": ...}' JSON row per query (ids, scores, ms = search-only
time) and one '[RUN] ... qps=' line per (setting, pass), settings outer. --workers W runs W processes of --threads T
each, queries dealt round-robin, closed loop. With --threads 1 (the throughput configuration: one query per core)
the index is loaded once before forking and the workers share its pages copy-on-write, so W workers need one index
of memory; with more threads each worker loads its own (upstream's parallel scorer keeps per-thread state). Before
every (setting, pass) the workers wait at a barrier until all of them have finished the previous one, so a setting's
wall time (first worker's start to last worker's end) does not include the drift of earlier settings.
"""
import argparse, json, os, resource, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "upstream"))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
import numpy as np


def cmd_convert(a):
    import shutil
    src = os.path.abspath(a.plaid_index)
    plan = json.load(open(os.path.join(src, "plan.json")))
    cfg = plan["config"]
    if cfg["nbits"] not in (2, 4):
        raise SystemExit(f"WARP supports 2- and 4-bit residuals; {src} has {cfg['nbits']}")
    view = os.path.abspath(a.out) + ".view"
    shutil.rmtree(view, ignore_errors=True)
    os.makedirs(view)
    for f in os.listdir(src):
        if f not in ("plan.json", "ivf.pid.pt"):
            os.symlink(os.path.join(src, f), os.path.join(view, f))
    import torch
    ivf, lengths = torch.load(os.path.join(src, "ivf.pid.pt"))
    n = int(lengths.sum())
    if ivf.numel() < n or bool((ivf[n:] != 0).any()):
        raise SystemExit(f"{src}/ivf.pid.pt: {ivf.numel()} entries for lengths summing to {n}, tail not zero padding")
    torch.save((ivf[:n].clone(), lengths), os.path.join(view, "ivf.pid.pt"))
    print(json.dumps({"ivf_padding_cut": ivf.numel() - n}))
    from warp.modeling.xtr import DOC_MAXLEN, QUERY_MAXLEN
    shown = dict(plan)
    shown["config"] = dict(cfg, checkpoint="google/xtr-base-en", doc_maxlen=DOC_MAXLEN, query_maxlen=QUERY_MAXLEN)
    json.dump(shown, open(os.path.join(view, "plan.json"), "w"))
    from warp.engine.utils.index_converter import convert_index
    t = time.time()
    convert_index(view, os.path.abspath(a.out))
    # Record what the index is (the view's plan.json is for the converter only).
    json.dump({"source": src, "source_config": {k: cfg.get(k) for k in ("checkpoint", "dim", "nbits", "doc_maxlen",
                                                                       "query_maxlen")},
               "num_partitions": plan["num_partitions"], "num_chunks": plan["num_chunks"],
               "upstream": "jlscheerer/xtr-warp@cca97613", "convert_s": round(time.time() - t, 1)},
              open(os.path.join(a.out, "warp_mvr.json"), "w"), indent=1)
    shutil.rmtree(view)
    print(json.dumps({"index": a.out, "nbits": cfg["nbits"], "convert_s": round(time.time() - t, 1)}))


EMB = OFF = LENS = None


class PrecomputedEncoder:
    """Stands in for warp.indexing.collection_encoder.CollectionEncoder: rows of EMB instead of the XTR model."""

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


class _StopBeforeRepack(Exception):
    pass


def repack_residuals(path, nbits):
    """upstream convert_index's last step (residuals.compacted.pt -> residuals.repacked.compacted.pt), lean."""
    import torch
    from itertools import product
    # upstream's tables, built as upstream builds them
    reversed_bit_map = []
    mask = (1 << nbits) - 1
    for i in range(256):
        z = 0
        for j in range(8, 0, -nbits):
            x = (i >> (j - nbits)) & mask
            y = 0
            for k in range(nbits - 1, -1, -1):
                y += ((x >> (nbits - k - 1)) & 1) * (2**k)
            z |= y
            if j > nbits:
                z <<= nbits
        reversed_bit_map.append(z)
    reversed_bit_map = torch.tensor(reversed_bit_map).to(torch.uint8)
    keys_per_byte = 8 // nbits
    if len(np.load(os.path.join(path, "bucket_weights.npy"))) != 2**nbits:
        raise SystemExit("bucket_weights does not have 2^nbits entries")
    decompression_lookup_table = torch.tensor(
        list(product(list(range(2**nbits)), repeat=keys_per_byte))).to(torch.uint8)

    def upstream(r):   # upstream's expression, verbatim
        d = decompression_lookup_table[reversed_bit_map[r.long()].long()]
        if nbits == 4:
            return 2**4 * d[:, :, 0] + d[:, :, 1]
        return 2**6 * d[:, :, 0] + 2**4 * d[:, :, 1] + 2**2 * d[:, :, 2] + d[:, :, 3]

    table = upstream(torch.arange(256, dtype=torch.uint8).reshape(1, 256)).reshape(256)
    t = time.time()
    r = torch.load(os.path.join(path, "residuals.compacted.pt"))
    sample = r[torch.randint(0, r.shape[0], (1 << 20,))]
    if not torch.equal(table[sample.long()], upstream(sample)):
        raise SystemExit("repack table differs from upstream's expression")
    step = 1 << 22
    for s in range(0, r.shape[0], step):
        r[s:s + step] = table[r[s:s + step].long()]
    torch.save(r, os.path.join(path, "residuals.repacked.compacted.pt"))
    print(f"> Repacked residuals {tuple(r.shape)} in {time.time() - t:.0f} s", flush=True)


def convert_lean(path):
    """upstream convert_index(path) in place, with repack_residuals as its last step."""
    import builtins
    import warp.engine.utils.index_converter as ic

    def stop(*args, **kwargs):
        if args and args[0] == "> Repacking residuals":
            raise _StopBeforeRepack
        builtins.print(*args, **kwargs)
    ic.print = stop
    try:
        ic.convert_index(path)
        raise SystemExit("upstream convert_index finished without reaching its repacking step")
    except _StopBeforeRepack:
        pass
    finally:
        del ic.print
    repack_residuals(path, json.load(open(os.path.join(path, "plan.json")))["config"]["nbits"])


def cmd_repack(a):
    repack_residuals(a.index, json.load(open(os.path.join(a.index, "plan.json")))["config"]["nbits"])


def cmd_index(a):
    global EMB, OFF, LENS
    n, d = (int(x) for x in np.fromfile(a.emb, np.int32, 2))
    EMB = np.memmap(a.emb, np.float32, "r", 8, (n, d))
    LENS = np.fromfile(a.doclens, np.int32)[1:].astype(np.int64)
    OFF = np.r_[0, np.cumsum(LENS)]
    if OFF[-1] != n:
        raise SystemExit(f"doclens cover {OFF[-1]} tokens, embeddings have {n}")
    import warp.indexing.collection_indexer as ci
    class NoCheckpoint:   # never loaded; the GPU path calls .cuda() on it
        def cuda(self):
            return self
    ci.Checkpoint = lambda *args, **kwargs: NoCheckpoint()
    ci.CollectionEncoder = PrecomputedEncoder
    from warp import Indexer
    from warp.infra import Run, RunConfig, ColBERTConfig
    from warp.modeling.xtr import DOC_MAXLEN, QUERY_MAXLEN
    t0 = time.time()
    # index_root in the run context too (as baseline/plaid's adapter): the launcher merges the run context's config
    # over the indexer's, and the context's default (None) would send the index to INDEX_ROOT/mvr/indexes/NAME
    with Run().context(RunConfig(nranks=1, experiment="mvr", root=a.index_root, index_root=a.index_root,
                                 avoid_fork_if_possible=True)):
        config = ColBERTConfig(nbits=a.nbits, dim=d, doc_maxlen=DOC_MAXLEN, query_maxlen=QUERY_MAXLEN,
                               checkpoint="google/xtr-base-en", index_root=a.index_root)
        path = Indexer(checkpoint="google/xtr-base-en", config=config).index(
            name=a.name, collection=[str(i) for i in range(len(LENS))], overwrite="force_silent_overwrite")
    built = time.time() - t0
    plan = json.load(open(os.path.join(path, "plan.json")))
    convert_lean(path)   # in place, as upstream's utils.py index
    json.dump({"source": "warp_mvr.py index", "embeddings": a.emb, "source_config": {
                   "checkpoint": "google/xtr-base-en", "dim": d, "nbits": a.nbits, "doc_maxlen": DOC_MAXLEN,
                   "query_maxlen": QUERY_MAXLEN}, "num_partitions": plan["num_partitions"],
               "num_chunks": plan["num_chunks"], "upstream": "jlscheerer/xtr-warp@cca97613",
               "index_s": round(built, 1), "convert_s": round(time.time() - t0 - built, 1)},
              open(os.path.join(path, "warp_mvr.json"), "w"), indent=1)
    print(json.dumps({"index": path, "documents": int(len(LENS)), "tokens": n, "nbits": a.nbits,
                      "num_partitions": plan["num_partitions"], "index_s": round(built, 1),
                      "total_s": round(time.time() - t0, 1),
                      "peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}), flush=True)


def read_plan(path):
    """Rows (ID, NPROBE, T_PRIME, BOUND): four fields, or an ID n<NPROBE>-t<T_PRIME>-b<BOUND> alone."""
    import re
    rows = []
    for line in open(path):
        if line.strip() and not line.startswith("#"):
            p = line.split()
            if len(p) == 1:
                m = re.fullmatch(r"n(\d+)-t(\d+k?|def)-b(\d+)", p[0])
                if not m:
                    raise SystemExit(f"{path}: plan row {p[0]!r} is not NAME NPROBE T_PRIME BOUND or n<N>-t<T>-b<B>")
                t = m.group(2)
                t = 0 if t == "def" else int(t[:-1]) * 1000 if t.endswith("k") else int(t)
                p = [p[0], m.group(1), t, m.group(3)]
            i, n, t, b = p
            rows.append((i, int(n), int(t), int(b)))
    return rows


def load_scorer(index, threads, nprobe, nbits):
    import torch
    torch.set_num_threads(threads)
    from warp.infra.config.config import ColBERTConfig
    from warp.engine.search.index_storage import IndexScorerWARP
    from warp.engine.search.parallel.parallel_index_storage import ParallelIndexScorerWARP
    config = ColBERTConfig(ncells=nprobe, nbits=nbits)
    if threads == 1:
        return config, IndexScorerWARP(index, config, use_gpu=False, load_index_with_mmap=False)
    return config, ParallelIndexScorerWARP(index, config, use_gpu=False, load_index_with_mmap=False,
                                           fused_decompression_merge=True)


def barrier(prefix, tag, w, n, timeout_s=7200):
    """Start barrier per (setting, pass): every worker waits until all have finished the previous
    setting, so a setting's wall time (first start to last finish) no longer includes the drift of earlier settings.
    Without it the walls of later settings were 1.2-5.7x the busiest worker's busy time (a WARP-XTR LoTTE tuning sweep)."""
    import glob
    open(f"{prefix}.bar-{tag}.w{w}", "w").close()
    t0 = time.time()
    while len(glob.glob(f"{prefix}.bar-{tag}.w*")) < n:
        if time.time() - t0 > timeout_s:
            print(f"worker {w}: barrier {tag} timed out", file=sys.stderr, flush=True)
            return
        time.sleep(0.005)


def worker(a, w, plan, out_path, loaded=None):
    import torch
    from warp.engine.constants import TPrimePolicy
    qh = np.fromfile(a.queries_file, np.int32, 3)
    nq_all, L, D = (int(x) for x in qh)
    qs = np.memmap(a.queries_file, np.float32, "r", 12, (nq_all, L, D))
    mine = [q for q in range(a.first, min(a.first + a.queries, nq_all)) if (q - a.first) % a.workers == w]
    if loaded is None:
        t = time.time()
        loaded = load_scorer(a.index_dir, a.threads, plan[0][1], index_nbits(a.index_dir)) + (time.time() - t,)
    config, s, load_s = loaded
    default_t_prime = s.t_prime
    with open(out_path, "w") as out:
        out.write(json.dumps({"worker": w, "load_s": round(load_s, 2),
                              "rss_after_load_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}) + "\n")
        for sid, nprobe, t_prime, bound in plan:
            s.nprobe = nprobe
            config.ncells = nprobe
            s.t_prime = TPrimePolicy(value=t_prime) if t_prime else default_t_prime
            s.bound = bound
            for p in range(a.passes):
                barrier(a.out_prefix, f"{sid}-{p}", w, a.workers)
                out.write(json.dumps({"sync": [sid, p, time.time()]}) + "\n")
                for q in mine:
                    Q = torch.from_numpy(np.ascontiguousarray(qs[q])).unsqueeze(0)
                    t = time.perf_counter()
                    pids, scores = s.rank(config, Q, k=a.k)
                    ms = (time.perf_counter() - t) * 1e3
                    out.write(json.dumps({"query": q, "config": sid, "pass": p, "ids": [int(x) for x in pids],
                                          "scores": [round(float(x), 4) for x in scores], "ms": round(ms, 3),
                                          "stages": {}}) + "\n")
                out.write(json.dumps({"done": [sid, p, time.time()]}) + "\n")
                out.flush()
        out.write(json.dumps({"peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}) + "\n")


def index_nbits(index_dir):
    return json.load(open(os.path.join(index_dir, "warp_mvr.json")))["source_config"]["nbits"]


def cmd_search(a):
    plan = read_plan(a.plan)
    tmp = [f"{a.out_prefix}.w{w}.jsonl" for w in range(a.workers)]
    loaded = None
    if a.threads == 1:  # shared before fork; otherwise fork before any torch work in the parent
        t = time.time()
        loaded = load_scorer(a.index_dir, 1, plan[0][1], index_nbits(a.index_dir)) + (time.time() - t,)
    pids = []
    for w in range(a.workers):
        pid = os.fork()
        if pid == 0:
            try:
                worker(a, w, plan, tmp[w], loaded)
                os._exit(0)
            except BaseException as e:
                print(f"worker {w} failed: {e!r}", file=sys.stderr, flush=True)
                os._exit(1)
        pids.append(pid)
    if not all(os.waitpid(p, 0)[1] == 0 for p in pids):
        raise SystemExit("a search worker failed")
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
    print(json.dumps({"config": {"engine": "warp", "upstream": "jlscheerer/xtr-warp@cca97613",
                                 "workers": a.workers, "threads": a.threads, "k": a.k,
                                 "queries": a.queries, "first": a.first, "passes": a.passes}}))
    for m in meta:
        print("[WORKER] " + json.dumps(m))
    for sid, *_ in plan:
        for p in range(a.passes):
            rs = sorted(rows[(sid, p)], key=lambda r: r["query"])
            for r in rs:
                print(json.dumps(r))
            wall = (end[(sid, p)] - start[(sid, p)]) * 1e3
            print(f"[RUN] mode=warp config={sid} pass={p} queries={len(rs)} wall_ms={wall:.1f} "
                  f"qps={1e3 * len(rs) / wall:.2f}", flush=True)
    for f in tmp:
        os.remove(f)
    import glob
    for f in glob.glob(f"{a.out_prefix}.bar-*"):
        os.remove(f)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert"); c.add_argument("plaid_index"); c.add_argument("out")
    i = sub.add_parser("index"); i.add_argument("emb"); i.add_argument("doclens"); i.add_argument("index_root")
    i.add_argument("name"); i.add_argument("--nbits", type=int, default=4, choices=(2, 4))
    r = sub.add_parser("repack"); r.add_argument("index")
    s = sub.add_parser("search")
    s.add_argument("index_dir"); s.add_argument("queries_file")
    s.add_argument("--plan", required=True); s.add_argument("--queries", type=int, default=1000)
    s.add_argument("--first", type=int, default=0); s.add_argument("--passes", type=int, default=2)
    s.add_argument("--k", type=int, default=100); s.add_argument("--workers", type=int, default=1)
    s.add_argument("--threads", type=int, default=1)
    s.add_argument("--out-prefix", default=f"/tmp/warp-{os.getpid()}")
    a = ap.parse_args()
    {"convert": cmd_convert, "index": cmd_index, "repack": cmd_repack, "search": cmd_search}[a.cmd](a)


if __name__ == "__main__":
    main()
