#!/usr/bin/env python3
"""Store EMVB's pq128.tar without its product-quantization codes and restore it byte for byte.

pq128/residuals.npy (uint8 [N][128]) is 99.6% of pq128.tar and a deterministic function of the token embeddings,
PLAID's centroids and token assignments (shared.tar) and the trained PQ codebook (pq128/pq_centroids.npy, kept).
baseline/emvb/py/emvb_build.py computed it as
    R = X - C[assignment]                       (numpy, float32; X = emb.bin rows, exactly the widened emb.f16.bin)
    codes = faiss.ProductQuantizer(128, 128, 8).compute_codes(R)       (faiss-cpu 1.8, CPU)
With m = 128 every subquantizer is one-dimensional (dsub = 1), and faiss 1.8 then encodes every vector with
compute_code -> fvec_L2sqr_ny_nearest_ref: dis[k] = (x - c_k) * (x - c_k) in float32 for the 256 centroids, then the
first k with the smallest dis (strict <, starting from HUGE_VALF). This tool evaluates exactly that rule, with the same
float32 operations, but only at the centroids that can win: in each 1-D codebook sorted by value, the rounded distance
is non-decreasing away from x on either side, so the two nearest centroids on each side decide, and any exact tie that
could extend past them (or a non-finite value) falls back to all 256 centroids in faiss's order.

usage:
  restore_emvb.py strip   PQ_TAR SKEL                 write SKEL.tar (PQ_TAR without the code bytes of residuals.npy;
                                                      the .npy header and every other byte stay) and SKEL.json (cut
                                                      offset/length, sizes, sha256 of PQ_TAR and of the codes)
  restore_emvb.py check   SHARED_TAR PQ_TAR EMB [W]   recompute every code, compare with PQ_TAR's (counts differences)
  restore_emvb.py restore SHARED_TAR SKEL EMB OUT [W] rebuild OUT (= the original PQ_TAR) from SKEL.tar/.json, verify
                                                      its sha256; written as OUT.part, renamed when it matches
EMB: emb.f16.bin or emb.bin (int32 N, int32 D, then float16/float32 values). Inputs are memory-mapped (the members of
the tars in place, nothing extracted). W worker processes (default 16) over 2^18-token blocks. Needs only numpy.
"""
import hashlib, json, os, resource, sys, tarfile, time
from multiprocessing import Pool

import numpy as np

BLOCK = 1 << 18
K = 256
G = {}


def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S %Z')}] {msg}", flush=True)


def npy_in_tar(tar, name):
    """(dtype, shape, absolute offset of the array data) of member `name` of an uncompressed tar"""
    with tarfile.open(tar) as t:
        m = t.getmember(name)
    with open(tar, "rb") as f:
        f.seek(m.offset_data)
        v = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, v)
        assert not fortran
        hdr = f.tell() - m.offset_data
    assert hdr + int(np.prod(shape)) * dtype.itemsize == m.size, (name, hdr, shape, m.size)
    return dtype, shape, m.offset_data + hdr


def emb_map(path):
    n, d = (int(x) for x in np.fromfile(path, "<i4", 2))
    dt = {2 * n * d: "<f2", 4 * n * d: "<f4"}[os.path.getsize(path) - 8]
    return np.memmap(path, dt, "r", 8, (n, d))


def init(shared, emb, pq_src, pq_off, out, out_off, mode):
    G["X"] = emb_map(emb)
    N, D = G["X"].shape
    dt, shape, off = npy_in_tar(shared, "shared/plaid_centroids.npy")
    G["C"] = np.array(np.memmap(shared, dt, "r", off, shape), np.float32)
    dt, shape, off = npy_in_tar(shared, "shared/index_assignment.npy")
    assert shape == (N,), shape
    G["A"] = np.memmap(shared, dt, "r", off, shape)
    P = np.array(np.memmap(pq_src, "<f4", "r", pq_off, (D * K,))).reshape(D, K)  # [m][k], dsub = 1
    G["P"] = P
    G["O"] = np.argsort(P, axis=1, kind="stable").astype(np.int16)  # sorted position -> faiss index
    G["S"] = np.take_along_axis(P, G["O"].astype(np.int64), 1)
    G["ref"] = np.memmap(out, np.uint8, "r+" if mode == "restore" else "r", out_off, (N, D))
    G["mode"] = mode


def encode(R):
    """faiss 1.8 ProductQuantizer(D, D, 8).compute_codes(R), exactly (see the module docstring)"""
    P, S, O = G["P"], G["S"], G["O"]
    n, D = R.shape
    out = np.empty((n, D), np.uint8)
    win = np.arange(-2, 2)  # sorted positions pos-2 .. pos+1 around x (S[pos-1] < x <= S[pos])
    fallback = 0
    for m in range(D):
        x = R[:, m]
        pos = np.searchsorted(S[m], x, "left")
        j = pos[:, None] + win
        ok = (j >= 0) & (j < K)
        jc = np.clip(j, 0, K - 1)
        d = x[:, None] - S[m][jc]
        d *= d
        d[~ok] = np.inf
        dmin = d.min(1)
        eq = d == dmin[:, None]
        code = np.where(eq, O[m][jc], K).min(1)
        # a centroid beyond the window can tie only if the window's outermost one on that side already ties
        risk = (eq[:, 0] & (j[:, 0] > 0)) | (eq[:, 3] & (j[:, 3] < K - 1)) | ~np.isfinite(dmin)
        if risk.any():
            xr = x[risk]
            dd = xr[:, None] - P[m][None, :]
            dd *= dd
            # faiss: first k with dd[k] < best, best starting at HUGE_VALF (NaN or all-inf rows -> 0)
            dd[np.isnan(dd)] = np.inf
            code[risk] = dd.argmin(1)
            fallback += int(risk.sum())
        out[:, m] = code
    return out, fallback


def work(t0):
    t = time.time()
    X, C, A = G["X"], G["C"], G["A"]
    t1 = min(t0 + BLOCK, len(X))
    R = np.asarray(X[t0:t1], np.float32) - C[np.asarray(A[t0:t1], np.int64)]
    codes, fb = encode(R)
    ref = G["ref"]
    if G["mode"] == "restore":
        ref[t0:t1] = codes
        bad = rows = 0
    else:
        ne = codes != ref[t0:t1]
        bad, rows = int(ne.sum()), int(ne.any(1).sum())
    return t0, t1 - t0, bad, rows, fb, time.time() - t, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def run(mode, shared, emb, pq_src, pq_off, out, out_off, W):
    N = emb_map(emb).shape[0]
    starts = list(range(0, N, BLOCK))
    t = time.time(); tot = bad = rows = fb = done = 0; rss = 0
    with Pool(W, init, (shared, emb, pq_src, pq_off, out, out_off, mode)) as p:
        for t0, n, b, r, f, dt, mr in p.imap_unordered(work, starts, chunksize=1):
            tot += n; bad += b; rows += r; fb += f; done += 1; rss = max(rss, mr)
            if b or done % 200 == 0 or done == len(starts):
                log(f"  {done}/{len(starts)} blocks, {tot} tokens, {bad} codes differ ({rows} tokens), "
                    f"{fb} full-codebook fallbacks, {time.time() - t:.0f} s")
    if mode == "restore":
        G.clear()
    log(f"{mode}: {tot} tokens x 128 codes in {time.time() - t:.0f} s with {W} workers; "
        f"max worker RSS {rss / 2**20:.2f} GiB; full-codebook fallbacks {fb}")
    return tot, bad, rows


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 26):
            h.update(b)
    return h.hexdigest()


def members(tar):
    with tarfile.open(tar) as t:
        return {m.name: (m.offset_data, m.size) for m in t.getmembers()}


def residual_cut(tar):
    mem = members(tar)
    with open(tar, "rb") as f:
        off0, size = mem["pq128/residuals.npy"]
        f.seek(off0)
        v = np.lib.format.read_magic(f)
        shape, fortran, dtype = np.lib.format._read_array_header(f, v)
        hdr = f.tell() - off0
    assert dtype == np.uint8 and not fortran and len(shape) == 2 and hdr + shape[0] * shape[1] == size
    return mem, off0 + hdr, shape


def strip(tar, skel):
    t = time.time()
    mem, cut, shape = residual_cut(tar)
    length = shape[0] * shape[1]
    total = os.path.getsize(tar)
    h, hc = hashlib.sha256(), hashlib.sha256()
    with open(tar, "rb") as f, open(skel + ".tar.part", "wb") as o:
        pos = 0
        while pos < total:
            b = f.read(min(1 << 26, total - pos))
            h.update(b)
            a, z = pos, pos + len(b)
            lo, hi = max(a, cut), min(z, cut + length)
            if lo < hi:
                o.write(b[:lo - a]); hc.update(b[lo - a:hi - a]); o.write(b[hi - a:])
            else:
                o.write(b)
            pos = z
    info = {"source": os.path.abspath(tar), "tar_bytes": total, "tar_sha256": h.hexdigest(),
            "cut_offset": cut, "cut_bytes": length, "codes_shape": list(shape), "codes_sha256": hc.hexdigest(),
            "skeleton_bytes": total - length, "pq_centroids_offset": npy_in_tar(tar, "pq128/pq_centroids.npy")[2],
            "members": {k: list(v) for k, v in mem.items()}}
    assert info["pq_centroids_offset"] < cut
    assert os.path.getsize(skel + ".tar.part") == info["skeleton_bytes"]
    os.replace(skel + ".tar.part", skel + ".tar")
    json.dump(info, open(skel + ".json", "w"), indent=1)
    log(f"strip: {tar} ({total} bytes) -> {skel}.tar ({info['skeleton_bytes']} bytes), cut {length} code bytes at "
        f"{cut}; sha256 {info['tar_sha256']}; {time.time() - t:.0f} s")


def restore(shared, skel, emb, out, W):
    t = time.time()
    info = json.load(open(skel + ".json"))
    cut, length, total = info["cut_offset"], info["cut_bytes"], info["tar_bytes"]
    N, D = info["codes_shape"]
    assert emb_map(emb).shape == (N, D)
    part = out + ".part"
    with open(skel + ".tar", "rb") as f, open(part, "wb") as o:
        rem = cut
        while rem:
            b = f.read(min(1 << 26, rem)); o.write(b); rem -= len(b)
        o.truncate(cut + length); o.seek(cut + length)
        while b := f.read(1 << 26):
            o.write(b)
    assert os.path.getsize(part) == total
    log(f"restore: skeleton copied to {part} ({time.time() - t:.0f} s)")
    run("restore", shared, emb, skel + ".tar", info["pq_centroids_offset"], part, cut, W)
    t2 = time.time()
    s = sha256(part)
    ok = s == info["tar_sha256"]
    log(f"restore: sha256 {s} {'MATCHES' if ok else 'DIFFERS FROM ' + info['tar_sha256']} ({time.time() - t2:.0f} s)")
    if not ok:
        sys.exit(1)
    os.replace(part, out)
    log(f"restore: {out} written, {time.time() - t:.0f} s in all")


def main():
    a = sys.argv[1:]
    if a[:1] == ["strip"] and len(a) == 3:
        return strip(a[1], a[2])
    if a[:1] == ["check"] and len(a) in (4, 5):
        shared, tar, emb = a[1:4]
        W = int(a[4]) if len(a) > 4 else 16
        _, cut, shape = residual_cut(tar)
        log(f"check: {tar}, codes {shape} at byte {cut}; emb {emb}; shared {shared}")
        tot, bad, rows = run("check", shared, emb, tar, npy_in_tar(tar, "pq128/pq_centroids.npy")[2], tar, cut, W)
        log(f"RESULT check: {tot} tokens, {bad} of {tot * shape[1]} codes differ ({rows} tokens)"
            f"{' -> IDENTICAL' if bad == 0 else ''}")
        sys.exit(1 if bad else 0)
    if a[:1] == ["restore"] and len(a) in (5, 6):
        return restore(a[1], a[2], a[3], a[4], int(a[5]) if len(a) > 5 else 16)
    sys.exit(__doc__)


if __name__ == "__main__":
    main()
