#!/usr/bin/env python3
"""Exact MaxSim top-k of every query on one GPU (the ground truth gt.tsv), and its agreement with a supplied gt.tsv.

usage: exact_maxsim.py EMB DOCLENS QUERIES GT OUT_PREFIX [--queries 100] [--first 0] [--k 100] [--chunk 4194304] [--readers 32]
Inputs in the formats of dataset/README.md (embeddings float32[N, D], doclens int32[M], queries float32[Q, L, D],
gt.tsv: query, document, rank[, score]). For each query, score(q, d) = sum over the query's tokens of the maximum dot
product with d's tokens, in float32 (cuBLAS SGEMM, TF32 off), over every document; the top k are kept. Zero query
rows (XTR's padding) add nothing to a score. Writes OUT_PREFIX.exact.tsv (query, document, rank, score) and, when GT
is not empty, OUT_PREFIX.json: per-query overlap of the exact and supplied top 10 / top 100, identical top-10 order,
and, when gt.tsv has scores, their difference from the exact scores. GT /dev/null: the ranking alone (how the XTR
ground truth was made: `cut -f1-4 OUT_PREFIX.exact.tsv > gt.tsv`).
This is the paper's ground-truth check, with this docstring and the empty-GT exit added.
"""
import argparse, json, os, time
os.environ.setdefault("CUPY_TF32", "0")
import numpy as np
import cupy as cp

ap = argparse.ArgumentParser()
ap.add_argument("emb"); ap.add_argument("doclens"); ap.add_argument("queries"); ap.add_argument("gt"); ap.add_argument("out")
ap.add_argument("--queries", type=int, default=100, dest="nq")
ap.add_argument("--first", type=int, default=0)
ap.add_argument("--k", type=int, default=100)
ap.add_argument("--chunk", type=int, default=1 << 22, help="document tokens per GPU chunk (whole documents)")
ap.add_argument("--rows", type=int, default=1024, help="query-token rows per GEMM batch (a multiple of L)")
ap.add_argument("--in-place", action="store_true", help="GEMMs read the pinned host chunk directly (3x slower on GH200)")
ap.add_argument("--readers", type=int, default=32, help="concurrent reads of the embeddings file")
ap.add_argument("--max-docs", type=int, default=0, help="score only the first documents (smoke test; no gt comparison)")
a = ap.parse_args()
t0 = time.time()

hdr = np.fromfile(a.emb, dtype=np.int32, count=2); N, D = int(hdr[0]), int(hdr[1])
emb = np.memmap(a.emb, dtype=np.float32, mode="r", offset=8, shape=(N, D))
lens = np.fromfile(a.doclens, dtype=np.int32)[1:].astype(np.int64)
M = len(lens)
off = np.r_[0, np.cumsum(lens)]
if off[-1] != N:
    raise SystemExit(f"doclens cover {off[-1]} tokens, embeddings have {N}")
if a.max_docs:
    M = min(M, a.max_docs); off = off[:M + 1]
qh = np.fromfile(a.queries, dtype=np.int32, count=3); Q, L, QD = (int(x) for x in qh)
if QD != D:
    raise SystemExit(f"query dimension {QD} != document dimension {D}")
nq = min(a.nq, Q - a.first)
qs = np.memmap(a.queries, dtype=np.float32, mode="r", offset=12, shape=(Q, L, D))[a.first:a.first + nq]
qrows = cp.asarray(np.ascontiguousarray(qs.reshape(nq * L, D)))      # (nq*L, D)
R = max(L, a.rows // L * L)
print(f"{M} documents, {N} tokens, dim {D}; {nq} queries x {L} tokens", flush=True)

# max over each document's tokens, per query-token column: S is (T, R) row-major, docs contiguous in T
segmax = cp.RawKernel(r'''
extern "C" __global__ void segmax(const float* S, const long long* off, int nd, int R, float* out) {
    int d = blockIdx.x; int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (d >= nd || c >= R) return;
    float m = -3.402823466e38f;
    for (long long t = off[d]; t < off[d + 1]; ++t) m = fmaxf(m, S[t * R + c]);
    out[(long long)d * R + c] = m;
}''', "segmax")

k = a.k
best_s = np.full((nq, k), -np.inf, np.float32)
best_d = np.full((nq, k), -1, np.int64)

# document-aligned chunks; the longest document bounds a chunk from below
bounds = [0]
while bounds[-1] < M:
    d0 = bounds[-1]
    bounds.append(max(d0 + 1, int(np.searchsorted(off, off[d0] + a.chunk, side="right")) - 1))
cap = int(max(off[b1] - off[b0] for b0, b1 in zip(bounds, bounds[1:])))

# Two pinned host buffers the GPU can address directly (NVLink-C2C on GH200); the next chunk is read from disk into
# one while the GPU works on the other.
pinned = [cp.cuda.alloc_pinned_memory(cap * D * 4) for _ in range(2)]
host = [np.frombuffer(p, np.float32, cap * D).reshape(cap, D) for p in pinned]
dev = [cp.ndarray((cap, D), cp.float32, cp.cuda.MemoryPointer(cp.cuda.UnownedMemory(p.ptr, cap * D * 4, p), 0))
       for p in pinned]
import concurrent.futures as cf  # noqa: E402
fd = os.open(a.emb, os.O_RDONLY)
readers = cf.ThreadPoolExecutor(a.readers)   # concurrent preads: a network file system scales with requests in flight
PIECE = 64 << 20


def read_piece(view, pos):
    got = 0
    while got < len(view):
        n = os.preadv(fd, [view[got:]], pos + got)
        if n <= 0:
            raise IOError(f"short read at {pos + got}")
        got += n


def load(i, slot):
    t_lo, t_hi = off[bounds[i]], off[bounds[i + 1]]
    view = memoryview(host[slot][:t_hi - t_lo]).cast("B")
    base = 8 + int(t_lo) * D * 4
    list(readers.map(lambda o: read_piece(view[o:o + PIECE], base + o), range(0, len(view), PIECE)))


pool = cf.ThreadPoolExecutor(1)
pending = pool.submit(load, 0, 0)
for chunks in range(len(bounds) - 1):
    d0, d1 = bounds[chunks], bounds[chunks + 1]
    slot = chunks % 2
    pending.result()
    cp.cuda.Device().synchronize()   # the other slot is no longer read by the GPU
    if chunks + 2 < len(bounds):
        pending = pool.submit(load, chunks + 1, 1 - slot)
    t_lo, t_hi = off[d0], off[d1]
    X = dev[slot][:t_hi - t_lo]                                        # (T, D), host-resident
    if not a.in_place:
        X = cp.array(X)   # one pass over NVLink-C2C; each GEMM would otherwise re-read host memory per query batch
    loc = cp.asarray(off[d0:d1 + 1] - t_lo)
    nd = d1 - d0
    for r0 in range(0, nq * L, R):
        r1 = min(r0 + R, nq * L)
        S = X @ qrows[r0:r1].T                                         # (T, r) float32
        r = r1 - r0
        mx = cp.empty((nd, r), cp.float32)
        segmax((nd, (r + 255) // 256), (256,), (S, loc, np.int32(nd), np.int32(r), mx))
        sc = mx.reshape(nd, r // L, L).sum(axis=2)                     # (nd, queries in this batch)
        kk = min(k, nd)
        idx = cp.argpartition(-sc, kk - 1, axis=0)[:kk]                # (kk, nqb)
        top = cp.take_along_axis(sc, idx, axis=0)
        q0 = r0 // L
        top, idx = cp.asnumpy(top).T, cp.asnumpy(idx).T + d0           # (nqb, kk)
        allv = np.concatenate([best_s[q0:q0 + top.shape[0]], top], 1)
        alld = np.concatenate([best_d[q0:q0 + top.shape[0]], idx], 1)
        keep = np.argsort(-allv, axis=1, kind="stable")[:, :k]
        best_s[q0:q0 + top.shape[0]] = np.take_along_axis(allv, keep, 1)
        best_d[q0:q0 + top.shape[0]] = np.take_along_axis(alld, keep, 1)
        del S, mx, sc
    if (chunks + 1) % 10 == 0:
        print(f"  {d1}/{M} documents, {time.time() - t0:.0f} s", flush=True)

order = np.argsort(-best_s, axis=1, kind="stable")
best_s = np.take_along_axis(best_s, order, 1); best_d = np.take_along_axis(best_d, order, 1)
with open(f"{a.out}.exact.tsv", "w") as f:
    for i in range(nq):
        for rnk in range(k):
            f.write(f"{a.first + i}\t{best_d[i, rnk]}\t{rnk + 1}\t{best_s[i, rnk]:.6f}\n")

if a.max_docs or os.path.getsize(a.gt) == 0:
    raise SystemExit(0)
gt, gscore = {}, {}
for line in open(a.gt):
    p = line.split()
    q = int(p[0])
    if a.first <= q < a.first + nq:
        gt.setdefault(q, []).append((int(p[2]), int(p[1])))
        if len(p) > 3:
            gscore[(q, int(p[1]))] = float(p[3])
o10, o100, same10, sdiff = [], [], 0, []
for i in range(nq):
    q = a.first + i
    ref = [d for _, d in sorted(gt.get(q, []))]
    ex = list(best_d[i])
    o10.append(len(set(ex[:10]) & set(ref[:10])) / 10)
    o100.append(len(set(ex[:k]) & set(ref[:k])) / max(1, min(k, len(ref))))
    same10 += ex[:10] == ref[:10]
    for rnk, d in enumerate(ex):
        if (q, d) in gscore:
            sdiff.append(abs(gscore[(q, d)] - float(best_s[i, rnk])))
res = {"queries": nq, "documents": M, "tokens": N, "seconds": round(time.time() - t0, 1),
       "overlap_at_10": float(np.mean(o10)), "overlap_at_100": float(np.mean(o100)),
       "min_overlap_at_100": float(np.min(o100)), "identical_top10_order": same10 / nq,
       "queries_with_overlap100_below_0.99": int(np.sum(np.array(o100) < 0.99))}
if sdiff:
    res["score_abs_diff_mean"] = float(np.mean(sdiff)); res["score_abs_diff_max"] = float(np.max(sdiff))
json.dump(res, open(f"{a.out}.json", "w"), indent=1)
print(json.dumps(res), flush=True)
