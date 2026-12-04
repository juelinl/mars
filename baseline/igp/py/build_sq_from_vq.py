#!/usr/bin/env python3
"""Build an IGP index with another residual bit width from an existing IGP index's VQ stage.

Upstream's build (script/evaluation/technique/vq_sq_pack.vq_sq_ivf) is
  sample_vector -> faiss k-means (centroids; sample codes = vq.compress_into_codes on CUDA)
  -> compute_quantized_scalar(sample, centroids, sample codes, n_bit) -> cutoffs, weights
  -> per chunk: vq codes (compress_into_codes), residual codes (CompressResidualCode.compute_residual_code).
The VQ stage (sampling, k-means with faiss seed 123, assignment) does not depend on n_bit, so an index with another
n_bit can reuse SRC's centroid_l.npy and vq_code_l.npy. This script redoes only the n_bit-dependent part, with
upstream's own functions:

  build_sq_from_vq.py codes --dataset D --src SRC --work WORK [--check-chunks 3]      (GPU; needs torch)
      sample as upstream (vq.sample_itemID4kmeans + vq.get_sample_vecs_l, i.e. vq.sample_vector), sample codes
      = vq.compress_into_codes(sample, SRC centroids) -> WORK/sample_code_l.npy. Checks: sample codes vs
      SRC vq_code_l at the sampled token ids, and vq_sq_pack.compress_into_codes on a few of upstream's embedding
      chunks (same chunk boundaries as dataset_io.iter_embedding_chunks) vs SRC vq_code_l -> WORK/codes_check.json.
  build_sq_from_vq.py sq --dataset D --src SRC --work WORK --out OUT --n-bit 8 [--workers 64]   (CPU; IGP module)
      cutoff_l, weight_l = IGP.compute_quantized_scalar(sample, centroids, sample codes, n_bit); residual codes of
      every token = CompressResidualCode(...).compute_residual_code(vecs, SRC vq codes), computed in parallel over
      token ranges (each token's code depends only on that token, its centroid and the cutoffs) and written into
      OUT/residual_code_l.npy; OUT/centroid_l.npy and OUT/vq_code_l.npy are copies of SRC's;
      OUT/constructor_insert_item.json as upstream's build writes it. The cutoffs and weights are kept in WORK
      (cutoff_l-<n_bit>.npy, weight_l-<n_bit>.npy); a rerun with them there skips the sample and scalar stage.

Data: dataset_io binary layout, GPU_MVR_DATASET_ROOT/<dataset>/raw/{data.bin,doclens.bin} (--data-root).
"""
import argparse, json, os, shutil, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def setup(a):
    os.environ["IGP_DATA_MODE"] = "binary"
    os.environ["GPU_MVR_DATASET_ROOT"] = a.data_root
    os.environ["IGP_LOCAL_DATA_ROOT"] = os.path.join(a.work, "igp-local")  # unused (no legacy layout there)
    sys.path.insert(0, a.upstream)
    for m in ("faiss", "torch"):  # vq.py imports both at top level; the CPU step uses neither
        try:
            __import__(m)
        except ImportError:
            import types
            sys.modules[m] = types.ModuleType(m)
    from script.data import dataset_io
    from script.evaluation.technique import vq
    return dataset_io, vq


def sample(dataset_io, vq, dataset):
    # vq.sample_vector, keeping the sampled token ids (sample_vector drops them)
    vec_dim = dataset_io.embedding_dim(username="", dataset=dataset)
    n_item = dataset_io.load_doclens(username="", dataset=dataset).shape[0]
    ids = vq.sample_itemID4kmeans(n_item=n_item)
    vecs, _, vec_ids = vq.get_sample_vecs_l(sample_itemID_l=ids, DEFAULT_CHUNKSIZE=0, username="", dataset=dataset,
                                            vec_dim=vec_dim)
    return vecs, vec_ids


def chunk_bounds(doclens, max_tokens):
    # token ranges of dataset_io.iter_embedding_chunks
    out, start_doc, start_vec, n = [], 0, 0, len(doclens)
    while start_doc < n:
        tot, end = 0, start_doc
        while end < n:
            t = int(doclens[end])
            if tot > 0 and tot + t > max_tokens:
                break
            tot += t
            end += 1
        out.append((start_vec, start_vec + tot))
        start_doc, start_vec = end, start_vec + tot
    return out


def cmd_codes(a):
    import torch
    dataset_io, vq = setup(a)
    from script.evaluation.technique import vq_sq_pack
    os.makedirs(a.work, exist_ok=True)
    rep = {"dataset": a.dataset, "src": a.src, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    centroid_l = np.load(os.path.join(a.src, "centroid_l.npy"))
    vq_code_l = np.load(os.path.join(a.src, "vq_code_l.npy"), mmap_mode="r")
    t = time.time()
    vecs, vec_ids = sample(dataset_io, vq, a.dataset)
    rep["sample_vecs"] = int(len(vecs)); rep["sample_read_s"] = round(time.time() - t, 1)
    print(json.dumps(rep), flush=True)
    t = time.time()
    codes = np.array(vq.compress_into_codes(embs=vecs, centroid_l=centroid_l), dtype=np.uint32)
    rep["sample_codes_s"] = round(time.time() - t, 1)
    ref = np.asarray(vq_code_l[vec_ids.astype(np.int64)])
    rep["sample_code_mismatch"] = int(np.sum(codes != ref))
    np.save(os.path.join(a.work, "sample_code_l.npy"), codes)
    np.save(os.path.join(a.work, "sample_vec_ids.npy"), vec_ids)
    print(json.dumps(rep), flush=True)

    doclens = dataset_io.load_doclens(username="", dataset=a.dataset)
    bounds = chunk_bounds(doclens, int(os.environ.get("IGP_BINARY_MAX_TOKENS_PER_CHUNK", "262144")))
    assert bounds[-1][1] == len(vq_code_l), (bounds[-1], len(vq_code_l))
    pick = sorted(set(int(i) for i in np.linspace(0, len(bounds) - 1, a.check_chunks)))
    mm = dataset_io.load_embedding_memmap(username="", dataset=a.dataset)
    cen_cuda = torch.Tensor(centroid_l).to("cuda")
    checks = []
    for i in pick:
        s, e = bounds[i]
        c = vq_sq_pack.compress_into_codes(embs=np.array(mm[s:e], dtype=np.float32), centroid_l_cuda=cen_cuda)
        checks.append({"chunk": i, "tokens": e - s, "mismatch": int(np.sum(c.numpy().astype(np.uint32) != vq_code_l[s:e]))})
        print(json.dumps(checks[-1]), flush=True)
    rep["n_chunks"] = len(bounds); rep["chunk_checks"] = checks
    json.dump(rep, open(os.path.join(a.work, "codes_check.json"), "w"), indent=1)
    print(json.dumps(rep), flush=True)


G = {}


def _init(module_dir, centroid_l, cutoff_l, weight_l, n_bit, data_path, n_vec, dim, vq_path, out_path):
    sys.path.insert(0, module_dir)
    import IGP
    G["sq"] = IGP.CompressResidualCode(centroid_l=centroid_l, cutoff_l=cutoff_l, weight_l=weight_l, n_bit=n_bit)
    G["npv"] = G["sq"].n_val_per_vec
    G["x"] = np.memmap(data_path, dtype=np.float32, mode="r", offset=8, shape=(n_vec, dim))
    G["vq"] = np.load(vq_path, mmap_mode="r")
    G["out"] = np.load(out_path, mmap_mode="r+")


def _work(r):
    s, e = r
    npv = G["npv"]
    res, = G["sq"].compute_residual_code(vec_l=np.array(G["x"][s:e], dtype=np.float32),
                                         code_l=np.ascontiguousarray(G["vq"][s:e], dtype=np.uint32))
    G["out"][s * npv:e * npv] = np.asarray(res, dtype=np.uint8)
    return e - s


def cmd_sq(a):
    import multiprocessing as mp
    dataset_io, vq = setup(a)
    sys.path.insert(0, a.module_dir)
    import IGP
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    centroid_l = np.load(os.path.join(a.src, "centroid_l.npy"))
    vq_path = os.path.join(a.src, "vq_code_l.npy")
    vq_code_l = np.load(vq_path, mmap_mode="r")
    cw, ww = os.path.join(a.work, f"cutoff_l-{a.n_bit}.npy"), os.path.join(a.work, f"weight_l-{a.n_bit}.npy")
    if os.path.exists(cw) and os.path.exists(ww):  # resume: the scalar stage of an earlier run
        cutoff_l, weight_l = np.load(cw), np.load(ww)
    else:
        vecs, vec_ids = sample(dataset_io, vq, a.dataset)
        codes = np.load(os.path.join(a.work, "sample_code_l.npy"))
        assert len(codes) == len(vecs) and np.array_equal(vec_ids, np.load(os.path.join(a.work, "sample_vec_ids.npy")))
        cutoff_l, weight_l = IGP.compute_quantized_scalar(item_vec_l=vecs, centroid_l=centroid_l, code_l=codes,
                                                          n_bit=a.n_bit)
        cutoff_l = np.array(cutoff_l, dtype=np.float32); weight_l = np.array(weight_l, dtype=np.float32)
        del vecs, codes
        np.save(cw, cutoff_l); np.save(ww, weight_l)
    np.save(os.path.join(a.out, "weight_l.npy"), weight_l)
    t_sq = time.time() - t0
    print(json.dumps({"stage": "scalar", "s": round(t_sq, 1), "weight_l": weight_l[:4].tolist()}), flush=True)

    data_path = str(dataset_io._binary_data_path(a.dataset))
    n_vec, dim = (int(x) for x in np.fromfile(data_path, np.int32, 2))
    assert n_vec == len(vq_code_l) and dim == centroid_l.shape[1]
    npv = IGP.CompressResidualCode(centroid_l=centroid_l, cutoff_l=cutoff_l, weight_l=weight_l,
                                   n_bit=a.n_bit).n_val_per_vec
    out_path = os.path.join(a.out, "residual_code_l.npy")
    np.lib.format.open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(n_vec * npv,)).flush()
    ranges = [(s, min(s + a.block, n_vec)) for s in range(0, n_vec, a.block)]
    t1, done = time.time(), 0
    with mp.get_context("fork").Pool(a.workers, _init, (a.module_dir, centroid_l, cutoff_l, weight_l, a.n_bit,
                                                        data_path, n_vec, dim, vq_path, out_path)) as pool:
        for k, n in enumerate(pool.imap_unordered(_work, ranges)):
            done += n
            if k % 50 == 0:
                print(f"residual {done}/{n_vec} {time.time() - t1:.0f}s", flush=True)
    t_res = time.time() - t1
    for f in ("centroid_l.npy", "vq_code_l.npy"):
        shutil.copyfile(os.path.join(a.src, f), os.path.join(a.out, f))
    doclens = dataset_io.load_doclens(username="", dataset=a.dataset)
    with open(os.path.join(a.out, "constructor_insert_item.json"), "w") as f:
        json.dump({"item_n_vec_l": doclens.tolist(), "n_item": int(len(doclens)), "vec_dim": dim,
                   "n_centroid": int(centroid_l.shape[0]), "n_bit": a.n_bit}, f)
    print(json.dumps({"stage": "done", "scalar_s": round(t_sq, 1), "residual_s": round(t_res, 1),
                      "total_s": round(time.time() - t0, 1), "workers": a.workers}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("codes", "sq"):
        s = sub.add_parser(name)
        s.add_argument("--dataset", required=True)
        s.add_argument("--src", required=True, help="existing IGP index dir whose VQ stage is reused")
        s.add_argument("--work", required=True, help="scratch dir (sample codes, checks, cutoffs)")
        s.add_argument("--data-root", required=True,
                       help="GPU_MVR_DATASET_ROOT: <root>/<dataset>/raw/{data.bin,doclens.bin}")
        s.add_argument("--upstream", default=os.path.join(HERE, os.pardir, "upstream"))
        if name == "codes":
            s.add_argument("--check-chunks", type=int, default=3)
        else:
            s.add_argument("--out", required=True)
            s.add_argument("--n-bit", type=int, default=8, choices=[1, 2, 4, 8])
            s.add_argument("--workers", type=int, default=64)
            s.add_argument("--block", type=int, default=1 << 20, help="tokens per task")
            s.add_argument("--module-dir", default=os.path.join(HERE, os.pardir, "upstream", "build"))
    a = ap.parse_args()
    (cmd_codes if a.cmd == "codes" else cmd_sq)(a)


if __name__ == "__main__":
    main()
