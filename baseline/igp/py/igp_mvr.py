#!/usr/bin/env python3
"""IGP (CPU, upstream/ with the patches in patches/) over precomputed token embeddings.

  igp_mvr.py search INDEX_DIR DOCLENS QUERIES --plan PLAN [--queries 1000] [--first 0] [--passes 2] [--k 100]
                    [--threads 8] [--mmap]

INDEX_DIR is an IGP index (centroid_l.npy, vq_code_l.npy, residual_code_l.npy, weight_l.npy), built from the same
precomputed embeddings in document order (IGP item ids = our document ids). DOCLENS (int32 count, int32 lengths) and
QUERIES (int32 Q, L, D, float32 [Q, L, D]) are the corpus's raw files. PLAN rows: ID NPROBE PROBE_TOPK (upstream's
search knobs; probe_topk >= k).

IGP's CPU search runs the queries of one call in parallel, one query per thread (OpenMP over queries): the
throughput mode. Each setting's pass is one search() call over the selected queries; qps = queries / wall time of
the call. Before timing, one untimed call builds the per-thread search state (the HNSW graph over the centroids),
which the patched IGP keeps across calls. ms per query is IGP's own per-query retrieval time. --mmap passes the
residual codes as a memory map (pages from the page cache) instead of reading them into memory.
Output follows the common search output format, so script/py/summarize.py scores it.
"""
import argparse, json, os, resource, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(a):
    sys.path.insert(0, a.module_dir)
    import IGP
    t = time.time()
    lens = np.fromfile(a.doclens, np.int32)[1:].astype(np.uint32)
    centroid_l = np.load(os.path.join(a.index_dir, "centroid_l.npy"))
    weight_l = np.load(os.path.join(a.index_dir, "weight_l.npy"))
    vq_code_l = np.load(os.path.join(a.index_dir, "vq_code_l.npy"))
    residual_code_l = np.load(os.path.join(a.index_dir, "residual_code_l.npy"), mmap_mode="r" if a.mmap else None)
    n_bit = int(np.log2(len(weight_l)))
    index = IGP.DocRetrieval(item_n_vec_l=lens.tolist(), n_item=len(lens), vec_dim=centroid_l.shape[1],
                             n_centroid=centroid_l.shape[0], n_bit=n_bit)
    index.load_quantization_index(centroid_l=centroid_l, vq_code_l=vq_code_l, weight_l=weight_l,
                                  residual_code_l=residual_code_l)
    return index, n_bit, time.time() - t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("index_dir"); s.add_argument("doclens"); s.add_argument("queries_file")
    s.add_argument("--plan", required=True); s.add_argument("--queries", type=int, default=1000)
    s.add_argument("--first", type=int, default=0); s.add_argument("--passes", type=int, default=2)
    s.add_argument("--k", type=int, default=100); s.add_argument("--threads", type=int, default=8)
    s.add_argument("--mmap", action="store_true")
    s.add_argument("--module-dir", default=os.path.join(HERE, os.pardir, "upstream", "build"))
    a = ap.parse_args()
    plan = [(p[0], int(p[1]), int(p[2])) for p in (l.split() for l in open(a.plan)) if p and not p[0].startswith("#")]
    Q, L, D = (int(x) for x in np.fromfile(a.queries_file, np.int32, 3))
    last = min(a.first + a.queries, Q)
    qs = np.ascontiguousarray(np.memmap(a.queries_file, np.float32, "r", 12, (Q, L, D))[a.first:last])
    index, n_bit, load_s = load(a)
    t = time.time()
    index.search(query_l=qs[:a.threads], topk=a.k, nprobe=plan[0][1], probe_topk=max(plan[0][2], a.k),
                 n_thread=a.threads)  # untimed: builds the per-thread search state
    warm_s = time.time() - t
    print(json.dumps({"config": {"engine": "igp", "upstream": "DBGroup-SUSTech/multi-vector-retrieval@68735eb",
                                 "patches": "baseline/igp", "n_bit": n_bit, "threads": a.threads, "mmap": a.mmap,
                                 "k": a.k, "queries": last - a.first, "first": a.first, "passes": a.passes}}))
    print("[LOAD] " + json.dumps({"load_s": round(load_s, 1), "search_state_build_s": round(warm_s, 1),
                                  "rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}))
    for sid, nprobe, probe_topk in plan:
        for p in range(a.passes):
            t = time.time()
            out = index.search(query_l=qs, topk=a.k, nprobe=nprobe, probe_topk=probe_topk, n_thread=a.threads)
            wall = time.time() - t
            _, est_dist_l, est_id_l, retrieval_time_l = out[0], out[1], out[2], out[3]
            for i in range(len(qs)):
                print(json.dumps({"query": a.first + i, "config": sid, "pass": p,
                                  "ids": [int(x) for x in est_id_l[i]],
                                  "scores": [round(float(x), 4) for x in est_dist_l[i]],
                                  "ms": round(float(retrieval_time_l[i]) * 1e3, 3), "stages": {}}))
            print(f"[RUN] mode=igp config={sid} pass={p} queries={len(qs)} wall_ms={wall * 1e3:.1f} "
                  f"qps={len(qs) / wall:.2f}", flush=True)
    print("[DONE] " + json.dumps({"peak_rss_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)}))


if __name__ == "__main__":
    main()
