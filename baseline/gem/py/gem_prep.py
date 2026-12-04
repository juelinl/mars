"""GEM preprocessing for our raw embedding files (emb.bin float32, doclens.bin).

  python py/gem_prep.py EMB DOCLENS OUTDIR [--fine K] [--graph-clusters C] [--top-r R] [--gpu]
                        [--coarse-iters 1000] [--fine-iters 20] [--threads T] [--seed 1234] [--reuse DIR]

Writes into OUTDIR:
  fine_centroids.npy  float32 [K, D]   fine codebook (spherical k-means over a token sample)
  codes.npy           int32 [tokens]   nearest fine centroid (max inner product) per token
  lengths.npy         int32 [docs]     our doclens, document order unchanged
and then runs upstream's own coarse stage (upstream/python/gem_preprocess, unmodified, with
gpu = false): coarse_centroids.npy, coarse_cluster_labels.npy, init_cluster_info.txt and
coarse_cluster_info.txt (graph clusters by TF-IDF over coarse codes, top_r per document).

Upstream takes the fine codebook and token codes as given ("fine-codebook training and token
encoding are upstream steps", i.e. ColBERT/PLAID's centroids and codes). We do the equivalent step
PLAID does: spherical k-means on a token sample (faiss's default 256 points per centroid),
K defaulting to PLAID's 2^floor(log2(16 sqrt(tokens))) (262,144 for LoTTE, upstream's LoTTE value).

The three fine outputs are written atomically; when OUTDIR already holds all three (an interrupted
run), the fine stage is skipped and only the coarse stage runs (its outputs must not exist).
"""
import argparse, math, os, sys, time
import numpy as np
import faiss

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "upstream", "python"))
from gem_preprocess.config import Config  # noqa: E402
from gem_preprocess.pipeline import run as coarse_run  # noqa: E402


def load(emb, doclens):
    n, d = np.fromfile(emb, dtype=np.int32, count=2)
    x = np.memmap(emb, dtype=np.float32, mode="r", offset=8, shape=(int(n), int(d)))
    m = int(np.fromfile(doclens, dtype=np.int32, count=1)[0])
    lens = np.fromfile(doclens, dtype=np.int32, count=m + 1)[1:]
    assert int(lens.sum()) == n and np.all(lens > 0), "doclens do not match emb.bin"
    return x, lens


def save(path, a):
    """np.save, atomically: an interrupted run leaves no partial file under the final name."""
    with open(path + ".part", "wb") as f:
        np.save(f, a)
    os.replace(path + ".part", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("emb"); ap.add_argument("doclens"); ap.add_argument("out")
    ap.add_argument("--fine", type=int, default=0, help="fine centroids (0 = PLAID's rule)")
    ap.add_argument("--graph-clusters", type=int, default=1024)
    ap.add_argument("--top-r", type=int, default=20)
    ap.add_argument("--coarse-iters", type=int, default=1000)
    ap.add_argument("--fine-iters", type=int, default=20)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--chunk", type=int, default=1 << 21)
    ap.add_argument("--gpu", action="store_true", help="fine k-means and code assignment on one GPU "
                    "(py/kmeans_cupy.py, the faiss spherical k-means algorithm in CuPy)")
    ap.add_argument("--reuse", default="", help="reuse fine_centroids/codes/lengths from this prep dir "
                    "(symlinked) and run only the coarse stage")
    a = ap.parse_args()
    faiss.omp_set_num_threads(a.threads)
    # larger BLAS blocks for the exhaustive k-means / assignment search (about 15% faster here)
    faiss.cvar.distance_compute_blas_query_bs = 16384
    faiss.cvar.distance_compute_blas_database_bs = 16384
    os.makedirs(a.out, exist_ok=True)
    x, lens = load(a.emb, a.doclens)
    n, d = x.shape
    if a.reuse:
        for f in ("fine_centroids.npy", "codes.npy", "lengths.npy"):
            os.symlink(os.path.abspath(os.path.join(a.reuse, f)), os.path.join(a.out, f))
        assert len(np.load(os.path.join(a.out, "codes.npy"), mmap_mode="r")) == n
        print(f"[PREP] reuse {a.reuse}; graph_clusters={a.graph_clusters} top_r={a.top_r}", flush=True)
        return coarse(a)
    k = a.fine or 2 ** int(math.floor(math.log2(16 * math.sqrt(n))))
    print(f"[PREP] docs={len(lens)} tokens={n} dim={d} fine={k} graph_clusters={a.graph_clusters} "
          f"top_r={a.top_r}", flush=True)
    fine = [os.path.join(a.out, f) for f in ("fine_centroids.npy", "codes.npy", "lengths.npy")]
    if all(os.path.exists(f) for f in fine):
        assert np.load(fine[0], mmap_mode="r").shape == (k, d) and len(np.load(fine[1], mmap_mode="r")) == n, \
            f"{a.out}: the fine codebook or codes there do not match this corpus and K"
        print(f"[PREP] fine codebook and codes from an earlier run in {a.out}; coarse stage only", flush=True)
        return coarse(a)

    t = time.time()
    rng = np.random.default_rng(a.seed)
    sample_n = min(n, 256 * k)
    idx = np.sort(rng.choice(n, sample_n, replace=False))
    sample = np.ascontiguousarray(x[idx])
    if a.gpu:
        import kmeans_cupy
        cent = kmeans_cupy.train(sample, k, niter=a.fine_iters, seed=a.seed)
    else:
        km = faiss.Kmeans(d, k, niter=a.fine_iters, spherical=True, seed=a.seed, verbose=True,
                          max_points_per_centroid=256)
        km.train(sample)
        cent = km.centroids.astype(np.float32)
    del sample
    print(f"[PREP] fine kmeans sample={sample_n} seconds={time.time() - t:.1f}", flush=True)

    t = time.time()
    if a.gpu:
        codes = kmeans_cupy.assign(x, cent, a.chunk)
    else:
        ip = faiss.IndexFlatIP(d)
        ip.add(cent)
        codes = np.empty(n, dtype=np.int32)
        for s in range(0, n, a.chunk):
            _, lab = ip.search(np.ascontiguousarray(x[s:s + a.chunk]), 1)
            codes[s:s + a.chunk] = lab[:, 0]
    print(f"[PREP] codes seconds={time.time() - t:.1f} used_centroids={len(np.unique(codes))}", flush=True)
    save(fine[0], cent)
    save(fine[1], codes)
    save(fine[2], lens.astype(np.int32))  # last: its presence means all three are complete
    del codes

    coarse(a)


def coarse(a):
    t = time.time()
    coarse_run(Config(codes=os.path.join(a.out, "codes.npy"), lengths=os.path.join(a.out, "lengths.npy"),
                      fine_centroids=os.path.join(a.out, "fine_centroids.npy"), output=a.out, shards=1,
                      graph_clusters=a.graph_clusters, top_r=a.top_r, iterations=a.coarse_iters, gpu=False))
    print(f"[PREP] coarse (upstream gem_preprocess) seconds={time.time() - t:.1f}", flush=True)


if __name__ == "__main__":
    main()
