"""Spherical k-means and max-inner-product assignment on one GPU with CuPy.

Follows faiss.Kmeans(spherical=True) (faiss Clustering): centroids initialized from a seeded random
permutation of the training points; each iteration assigns every point to its max-inner-product
centroid, recomputes centroids as cluster means, splits empty clusters the faiss way (copy a cluster
chosen with probability ~ (size - 1), perturb both copies by +-1/1024 on alternating dimensions,
halve its count), then L2-normalizes the centroids. Used because on the paper's GH200 (aarch64) the
conda-forge faiss-gpu 1.9.0 Python bindings expose no GPU classes (libfaiss has them, _swigfaiss
does not). FP32 GEMMs (no TF32). Kernels are chunked below 2^31 elements (larger ones fault).
"""
import time
import numpy as np
import cupy as cp
import cupyx

EPS = 1.0 / 1024.0


def _assign_gpu(xg, cg, block=4096):
    """labels (int32) and inner products of the best centroid for points xg (on GPU).
    Blocks keep every CuPy kernel below 2^31 elements (4096 x 262,144 scores = 2^30)."""
    n = xg.shape[0]
    lab = cp.empty(n, dtype=cp.int32)
    best = cp.empty(n, dtype=cp.float32)
    for s in range(0, n, block):
        sc = xg[s:s + block] @ cg.T
        a = cp.argmax(sc, axis=1)
        lab[s:s + block] = a
        best[s:s + block] = sc[cp.arange(sc.shape[0]), a]
    return lab, best


def train(sample, k, niter=20, seed=1234, verbose=True):
    n, d = sample.shape
    rng = np.random.default_rng(seed)
    xg = cp.asarray(sample, dtype=cp.float32)
    cg = xg[cp.asarray(rng.permutation(n)[:k])].copy()
    cg /= cp.linalg.norm(cg, axis=1, keepdims=True)
    t0 = time.time()
    for it in range(niter):
        lab, best = _assign_gpu(xg, cg)
        obj = float(best.sum())
        sums = cp.zeros((k, d), dtype=cp.float32)
        for s0 in range(0, n, 1 << 22):  # scatter_add over > 2^31 elements faults; 4M points x d per call
            cupyx.scatter_add(sums, lab[s0:s0 + (1 << 22)], xg[s0:s0 + (1 << 22)])
        cnt = cp.bincount(lab, minlength=k).astype(cp.int64)
        nz = cnt > 0
        cg = cp.where(nz[:, None], sums / cp.maximum(cnt, 1)[:, None].astype(cp.float32), cg)
        # faiss split_clusters for empty clusters
        hc = cp.asnumpy(cnt)
        empty = np.flatnonzero(hc == 0)
        nsplit = 0
        if len(empty):
            ch = cp.asnumpy(cg)
            for ci in empty:
                cj = 0
                while True:
                    p = (hc[cj] - 1.0) / float(n - k)
                    if rng.random() < p:
                        break
                    cj = (cj + 1) % k
                ch[ci] = ch[cj]
                even = np.arange(d) % 2 == 0
                ch[ci][even] *= 1 + EPS; ch[ci][~even] *= 1 - EPS
                ch[cj][even] *= 1 - EPS; ch[cj][~even] *= 1 + EPS
                hc[ci] = hc[cj] // 2
                hc[cj] -= hc[ci]
                nsplit += 1
            cg = cp.asarray(ch)
        cg /= cp.linalg.norm(cg, axis=1, keepdims=True)
        cp.cuda.Stream.null.synchronize()
        if verbose:
            print(f"  Iteration {it} ({time.time() - t0:.1f} s): objective={obj:.6g} "
                  f"nsplit={nsplit} max_size={int(hc.max())}", flush=True)
    del xg
    return cp.asnumpy(cg).astype(np.float32)


def assign(x, cent, chunk=1 << 21):
    """codes for every row of x (host array or memmap), streamed in chunks."""
    cg = cp.asarray(cent)
    out = np.empty(x.shape[0], dtype=np.int32)
    for s in range(0, x.shape[0], chunk):
        lab, _ = _assign_gpu(cp.asarray(np.ascontiguousarray(x[s:s + chunk])), cg)
        out[s:s + chunk] = cp.asnumpy(lab)
    return out
