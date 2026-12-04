#!/usr/bin/env python3
"""Build EMVB indexes from our embeddings, reusing a PLAID index's coarse partition (centroids + token assignments).

  emvb_build.py EMB DOCLENS PLAID_DIR OUT --variants pq128 [pq32 opq32 ...] [--parts 4] [--threads T]
                [--train-threads 16] [--sample 262144] [--seed 0] [--resume]

EMB is emb.bin (int32 N, int32 D, float32[N][D]) or its float16 copy emb.f16.bin (same header; every value widens
exactly to emb.bin's), read in --parts parallel token ranges (one pass over the file for all variants). PLAID_DIR is
a PLAID index as upstream writes it (metadata.json, centroids.pt, ivf.pid.pt, and per chunk i: i.codes.pt,
doclens.i.json) or its single-chunk copy from upstream colbert.utils.coalesce, which concatenates exactly these chunk
files. Writes

  OUT/shared/  index_assignment.npy (uint64 [N], PLAID's centroid of every token), centroids_to_pids.txt (line c =
               the sorted distinct documents with a token in centroid c, the upstream notebook's file without its
               duplicates), doclens.npy (int32 [M])
  OUT/<variant>/  residuals.npy (uint8 [N][m]: PQ codes of token - its PLAID centroid, rotated first for opq),
               pq_centroids.npy, centroids.npy (float32 [C][D], rotated for opq), opq_matrix.npy (opq only, A with
               rotated = A x), symlinks to the shared files, build.json

which is the directory layout perf_emvb / mvr_emvb read (upstream ConvertFaissIndex.ipynb). EMVB scores a document
token as <q, c> + <q, PQ(x - c)> whatever the assignment, so PLAID's assignment is a valid IVF for it; the paper
trains faiss IndexIVFPQ (k-means on 2^18 centroids) instead, here replaced by PLAID's k-means (LoTTE 2^17 centroids,
HotpotQA and MS MARCO 2^18). PQ: faiss ProductQuantizer(D, m, 8) trained on the residuals of --sample tokens taken as
random 4096-token ranges; opq: faiss OPQMatrix(D, m) trained on the same residuals, then the PQ on the rotated
residuals.
"""
import argparse, json, os, subprocess, sys, time
# conda-forge faiss links pthreads OpenBLAS: its threads on top of faiss's OpenMP threads oversubscribe the cores and
# OPQ training then spins for tens of minutes (48 threads). Faiss parallelizes the outer loops itself.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
# llvm-openmp threads otherwise keep spinning between parallel regions: an idle parent waiting on its encode parts
# held ~6 cores busy
os.environ.setdefault("KMP_BLOCKTIME", "0")
import numpy as np
import faiss

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ptload import load_pt  # noqa: E402

RANGE = 4096


def parse_variant(v):
    kind, m = (v[:3], v[3:]) if v.startswith("opq") else (v[:2], v[2:])
    assert kind in ("pq", "opq") and int(m) > 0 and 128 % int(m) == 0 and int(m) % 4 == 0, v
    return kind, int(m)


class Emb:
    """Token rows of emb.bin, or of its float16 copy (widened to float32, the same values)."""

    def __init__(self, path):
        self.path = path
        self.N, self.D = (int(x) for x in np.fromfile(path, "<i4", 2))
        payload = os.path.getsize(path) - 8
        dtype = {4 * self.N * self.D: "<f4", 2 * self.N * self.D: "<f2"}.get(payload)
        assert dtype, f"{path}: {payload} bytes after the header are neither float32 nor float16 [{self.N} x {self.D}]"
        self.mm = np.memmap(path, dtype, "r", 8, (self.N, self.D))

    def ranges(self, starts, n):
        """rows [s, s+n) for each s, concatenated"""
        return np.concatenate([np.asarray(self.mm[s:s + n], np.float32) for s in starts])

    def stream(self, t0, t1, chunk):
        """yield (start, rows) over [t0, t1) in chunks of `chunk` rows."""
        for s in range(t0, t1, chunk):
            yield s, np.asarray(self.mm[s:min(t1, s + chunk)], np.float32)


def plaid_partition(plaid):
    """PLAID's centroid of every token (int32 [N]) and tokens per document, in document order: the chunk files
    concatenated, which is what upstream colbert.utils.coalesce writes to 0.codes.pt and doclens.0.json."""
    n = json.load(open(os.path.join(plaid, "metadata.json")))["num_chunks"]
    codes = np.concatenate([np.asarray(load_pt(os.path.join(plaid, f"{i}.codes.pt"))) for i in range(n)])
    lens = [x for i in range(n) for x in json.load(open(os.path.join(plaid, f"doclens.{i}.json")))]
    return codes, np.array(lens, np.int64)


def shared(a, emb, log):
    out = os.path.join(a.out, "shared")
    os.makedirs(out, exist_ok=True)
    if a.resume and os.path.exists(os.path.join(out, "shared.json")):
        log(f"shared: reused {json.load(open(os.path.join(out, 'shared.json')))}")
        return (np.load(os.path.join(out, "plaid_centroids.npy")),
                np.load(os.path.join(out, "index_assignment.npy"), mmap_mode="r"))
    t = time.time()
    dl = np.fromfile(a.doclens, "<i4")
    M, dl = int(dl[0]), dl[1:].astype(np.int32)
    assert len(dl) == M and int(dl.sum()) == emb.N, (M, dl.sum(), emb.N)
    codes, pl = plaid_partition(a.plaid)
    assert np.array_equal(pl, dl), "PLAID doclens differ from DOCLENS: token order would not match"
    assert codes.shape == (emb.N,), codes.shape
    C = np.asarray(load_pt(os.path.join(a.plaid, "centroids.pt")), np.float32)
    np.save(os.path.join(out, "doclens.npy"), dl)
    np.save(os.path.join(out, "index_assignment.npy"), codes.astype(np.uint64))
    np.save(os.path.join(out, "plaid_centroids.npy"), C)
    # centroid -> distinct documents, from the assignments themselves
    pid = np.repeat(np.arange(M, dtype=np.int64), dl)
    key = np.unique(codes.astype(np.int64) * M + pid)  # sorted by centroid, then document
    cen, doc = key // M, key % M
    bounds = np.searchsorted(cen, np.arange(len(C) + 1))
    with open(os.path.join(out, "centroids_to_pids.txt"), "w") as f:
        for c in range(len(C)):
            f.write(" ".join(map(str, doc[bounds[c]:bounds[c + 1]].tolist())) + " \n")
    # compare with PLAID's own IVF (ivf.pid.pt: pids, lengths per centroid)
    ivf, lens = load_pt(os.path.join(a.plaid, "ivf.pid.pt"))
    lens = np.asarray(lens, np.int64)
    same = bool(np.array_equal(np.diff(bounds), lens) and
                np.array_equal(doc, np.asarray(ivf[:int(lens.sum())], np.int64)))
    info = {"documents": M, "tokens": emb.N, "centroids": len(C), "pairs": int(len(key)), "equals_plaid_ivf": same,
            "seconds": round(time.time() - t, 1)}
    json.dump(info, open(os.path.join(out, "shared.json"), "w"), indent=1)
    log(f"shared: {info}")
    return C, codes


def prepare(d, N, m, fresh=False):
    """residuals.npy (allocated; parts fill it) and the links to the shared files"""
    r = os.path.join(d, "residuals.npy")
    if fresh or not os.path.exists(r):
        np.lib.format.open_memmap(r, "w+", np.uint8, (N, m)).flush()
    for f in ("index_assignment.npy", "centroids_to_pids.txt", "doclens.npy"):
        if not os.path.lexists(os.path.join(d, f)):
            os.symlink(os.path.join("..", "shared", f), os.path.join(d, f))


def train(a, emb, C, codes, variants, log):
    rng = np.random.default_rng(a.seed)
    n_ranges = max(1, a.sample // RANGE)
    starts = np.sort(rng.choice(emb.N // RANGE, n_ranges, replace=False)) * RANGE
    t = time.time()
    X = emb.ranges(starts.tolist(), RANGE)
    idx = (starts[:, None] + np.arange(RANGE)[None, :]).ravel()
    R = X - C[np.asarray(codes[idx], np.int64)]
    agree = float(np.mean(np.argmax(X[:20000] @ C.T, 1) == codes[idx[:20000]]))
    log(f"sample: {len(X)} tokens in {n_ranges} ranges, read {time.time() - t:.0f} s; "
        f"PLAID code = fp32 argmax for {agree:.4f} of 20000; mean |residual| {np.linalg.norm(R, axis=1).mean():.4f}")
    out = {}
    if a.resume and all(os.path.exists(os.path.join(a.out, v, "pq_centroids.npy")) for v in variants):
        for v in variants:
            kind, m = parse_variant(v)
            d = os.path.join(a.out, v)
            prev = os.path.join(d, "train.json")
            out[v] = json.load(open(prev)) if os.path.exists(prev) else {"kind": kind, "m": m}
            prepare(d, emb.N, m)
        log(f"trained quantizers reused: {variants}")
        return out
    faiss.omp_set_num_threads(a.train_threads)  # OPQ32 on 262K tokens: 321 s at 16 threads, 432 s at 48
    for v in variants:
        kind, m = parse_variant(v)
        t = time.time()
        d = os.path.join(a.out, v)
        os.makedirs(d, exist_ok=True)
        A = None
        Rt = R
        if kind == "opq":
            opq = faiss.OPQMatrix(emb.D, m)
            opq.train(R)
            A = faiss.vector_to_array(opq.A).reshape(emb.D, emb.D).astype(np.float32)
            Rt = R @ A.T
            np.save(os.path.join(d, "opq_matrix.npy"), A)
        pq = faiss.ProductQuantizer(emb.D, m, 8)
        pq.train(np.ascontiguousarray(Rt))
        np.save(os.path.join(d, "pq_centroids.npy"), faiss.vector_to_array(pq.centroids))
        np.save(os.path.join(d, "centroids.npy"), np.ascontiguousarray(C if A is None else C @ A.T))
        err = float(np.mean(np.sum((Rt - pq.decode(pq.compute_codes(np.ascontiguousarray(Rt)))) ** 2, 1)))
        prepare(d, emb.N, m, fresh=True)
        out[v] = {"kind": kind, "m": m, "train_s": round(time.time() - t, 1), "sample_mse": err}
        json.dump(out[v], open(os.path.join(d, "train.json"), "w"), indent=1)
        log(f"{v}: trained in {time.time() - t:.0f} s, sample residual MSE {err:.6f}")
    return out


def encode_part(a):
    """child: encode tokens [t0, t1) for every variant into the preallocated residuals.npy files."""
    emb = Emb(a.emb)
    faiss.omp_set_num_threads(a.threads)
    C = np.load(os.path.join(a.out, "shared", "plaid_centroids.npy"))
    codes = np.load(os.path.join(a.out, "shared", "index_assignment.npy"), mmap_mode="r")
    vs = []
    for v in a.variants:
        kind, m = parse_variant(v)
        d = os.path.join(a.out, v)
        pq = faiss.ProductQuantizer(emb.D, m, 8)
        faiss.copy_array_to_vector(np.load(os.path.join(d, "pq_centroids.npy")).ravel(), pq.centroids)
        A = np.load(os.path.join(d, "opq_matrix.npy")) if kind == "opq" else None
        vs.append((pq, A, np.load(os.path.join(d, "residuals.npy"), mmap_mode="r+")))
    t = time.time()
    for s, X in emb.stream(a.t0, a.t1, 1 << 20):
        R = X - C[np.asarray(codes[s:s + len(X)], np.int64)]
        for pq, A, out in vs:
            Rt = np.ascontiguousarray(R if A is None else R @ A.T)
            out[s:s + len(X)] = pq.compute_codes(Rt)
    for _, _, out in vs:
        out.flush()
    print(json.dumps({"part": [a.t0, a.t1], "seconds": round(time.time() - t, 1)}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("emb"); ap.add_argument("doclens"); ap.add_argument("plaid"); ap.add_argument("out")
    ap.add_argument("--variants", nargs="+", required=True)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--threads", type=int, default=0, help="faiss threads per part (default cpus / parts)")
    ap.add_argument("--train-threads", type=int, default=16)
    ap.add_argument("--sample", type=int, default=262144)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="reuse OUT/shared and the trained quantizers (pq_centroids.npy, "
                    "opq_matrix.npy, centroids.npy) of an earlier run or copied from one; re-encode every token")
    ap.add_argument("--part", nargs=2, type=int, dest="trange", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.trange:
        a.t0, a.t1 = a.trange
        return encode_part(a)
    os.makedirs(a.out, exist_ok=True)
    logf = open(os.path.join(a.out, "build.log"), "a")

    def log(msg):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    t_all = time.time()
    emb = Emb(a.emb)
    log(f"emb {a.emb}: N={emb.N} D={emb.D} {emb.mm.dtype}; plaid {a.plaid}; variants {a.variants}")
    C, codes = shared(a, emb, log)
    info = train(a, emb, C, codes, a.variants, log)
    del codes
    threads = a.threads or max(1, os.cpu_count() // a.parts)
    bounds = np.linspace(0, emb.N, a.parts + 1).astype(np.int64)
    t = time.time()
    procs = [subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), a.emb, a.doclens, a.plaid, a.out,
                               "--variants", *a.variants, "--threads", str(threads),
                               "--part", str(bounds[i]), str(bounds[i + 1])]) for i in range(a.parts)]
    bad = [p.args[-2:] for p in procs if p.wait() != 0]
    if bad:
        raise SystemExit(f"encode parts failed: {bad}")
    log(f"encoded {emb.N} tokens x {len(a.variants)} variants in {a.parts} parts: {time.time() - t:.0f} s")
    for v, d in info.items():
        d.update({"emb": a.emb, "plaid": os.path.abspath(a.plaid), "sample": a.sample, "seed": a.seed,
                  "encode_s": round(time.time() - t, 1), "total_s": round(time.time() - t_all, 1),
                  "faiss": faiss.__version__})
        json.dump(d, open(os.path.join(a.out, v, "build.json"), "w"), indent=1)
    log("done")


if __name__ == "__main__":
    main()
