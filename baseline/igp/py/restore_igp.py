"""Restore (or check) an IGP index's residual_code_l.npy from the token embeddings and the index's small files.

residual_code_l.npy is a deterministic CPU function of the float32 token embeddings, centroid_l.npy, vq_code_l.npy and
the residual cutoffs. It mirrors upstream's C++ quantizer (src/include/alg/refine/ResidualScalarQuantizationIGPPipeline.hpp,
DBGroup-SUSTech/multi-vector-retrieval 68735eb, compiled with USE_CUDA=OFF; the GPU only made the VQ codes, which are
stored):
  cutoffs   ComputeQuantizedScalarPack on upstream's k-means sample: docs = random.seed(12345);
            random.sample(range(n_docs), min(1 + int(8 sqrt(120 n_docs)), n_docs)) (vq.sample_itemID4kmeans), all
            their tokens; error = float32(emb - centroid[code]) per value; cutoff[i] = the floor((i+1)/2^b * n)-th
            smallest error (nth_element), weight[w] = the floor((w+0.5)/2^b * n)-th smallest. The sample's codes
            are vq_code_l at the sampled tokens (the build's GPU assignment of the sample matched vq_code_l). The
            recomputed weights must equal the stored weight_l.npy (checked; the cutoffs come from the same values).
  codes     error = float32(emb - centroid[vq_code]) (one IEEE subtraction), sq = number of cutoffs <= error
            (std::upper_bound with error < cutoff = np.searchsorted side='right'); 8-bit: one byte per value;
            4-bit: two values per byte, the first in the high nibble. Tokens in file order; one flat uint8 array
            written as np.save does (header v1.0, 128 bytes).

usage: python restore_igp.py restore|check INDEX_DIR EMB [WORKERS] [--out FILE]
  INDEX_DIR  IGP-n_centroid_<C>-n_bit_<b>/ with centroid_l.npy, vq_code_l.npy, weight_l.npy,
             constructor_insert_item.json (document lengths, n_bit)
  EMB        token embeddings: emb.bin (int32 N, int32 D, float32 values) or emb.f16.bin (same header, float16
             values, each exactly the float32 value; converted with astype(float32))
  restore    writes INDEX_DIR/residual_code_l.npy (or --out FILE) if it does not exist (FILE.tmp, then renamed)
  check      recomputes every block and compares it with INDEX_DIR/residual_code_l.npy byte for byte
Needs numpy only. Memory: the cutoff stage holds the sample's errors twice (LoTTE 2 x 7.7 GB, MS MARCO 2 x 9 GB);
each worker about 1 GB (BLOCK = 262,144 tokens).
"""
import argparse, io, json, math, os, random, sys, time
from multiprocessing import get_context

import numpy as np

BLOCK = 1 << 18
G = {}


def open_emb(path):
    n, d = (int(x) for x in np.fromfile(path, dtype=np.int32, count=2))
    dt = np.float16 if path.endswith('.f16.bin') else np.float32
    return np.memmap(path, dtype=dt, mode='r', offset=8, shape=(n, d))


def errors(emb, cent, vq, s, e):
    return np.asarray(emb[s:e]).astype(np.float32) - cent[np.asarray(vq[s:e]).astype(np.int64)]


def cutoffs_from_sample(emb, cent, vq, doclens, n_bit):
    # vq.sample_itemID4kmeans + vq.get_sample_vecs_l (token ranges of the sampled docs, in doc order)
    n_item = len(doclens)
    k = min(1 + int(8 * np.sqrt(120 * n_item)), n_item)
    random.seed(12345)
    ids = np.sort(np.array(random.sample(range(n_item), k), dtype=np.int64))
    off = np.zeros(n_item + 1, dtype=np.int64); np.cumsum(doclens, out=off[1:])
    n_tok = int((off[ids + 1] - off[ids]).sum())
    err = np.empty((n_tok, emb.shape[1]), dtype=np.float32)
    o, i = 0, 0
    while i < k:  # runs of consecutive docs = one contiguous token range
        j = i + 1
        while j < k and ids[j] == ids[j - 1] + 1:
            j += 1
        s, e = int(off[ids[i]]), int(off[ids[j - 1] + 1])
        err[o:o + e - s] = errors(emb, cent, vq, s, e)
        o += e - s; i = j
    assert o == n_tok
    flat = err.reshape(-1); size = flat.size
    nq = 1 << n_bit
    q = [1.0 * x / nq for x in range(nq)]
    cut_idx = [math.floor(q[c + 1] * float(size)) for c in range(nq - 1)]
    w_idx = [math.floor((q[w] + 0.5 / nq) * float(size)) for w in range(nq)]
    part = np.partition(flat, sorted(set(cut_idx + w_idx)))  # exact order statistics, as nth_element gives
    return part[cut_idx].astype(np.float32), part[w_idx].astype(np.float32), k, n_tok


def codes(s, e):
    err = errors(G['emb'], G['cent'], G['vq'], s, e)
    sq = np.searchsorted(G['cut'], err.reshape(-1), side='right').astype(np.uint8).reshape(err.shape)
    if G['nbit'] == 8:
        return sq.reshape(-1)
    per = 8 // G['nbit']
    sq = sq.reshape(len(sq), -1, per)
    out = np.zeros(sq.shape[:2], dtype=np.uint8)
    for v in range(per):  # compress(): result = (result << n_bit) | code, first value in the high bits
        out = (out << G['nbit']) | sq[:, :, v]
    return out.reshape(-1)


def init(mode, emb_path, vq_path, res_path):
    G['emb'] = open_emb(emb_path)
    G['vq'] = np.load(vq_path, mmap_mode='r')
    G['res'] = np.load(res_path, mmap_mode='r' if mode == 'check' else 'r+')


def work(r):
    s, e = r
    t0 = time.time()
    c = codes(s, e)
    npv = G['npv']
    if G['mode'] == 'restore':
        G['res'][s * npv:e * npv] = c
        return s, e, 0, 0, time.time() - t0
    o = np.asarray(G['res'][s * npv:e * npv])
    diff = o != c
    nb = int(diff.sum())
    nr = int(diff.reshape(e - s, npv).any(axis=1).sum()) if nb else 0
    return s, e, nb, nr, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('mode', choices=['restore', 'check'])
    ap.add_argument('index_dir'); ap.add_argument('emb')
    ap.add_argument('workers', nargs='?', type=int, default=8)
    ap.add_argument('--out', help='restore: write here instead of INDEX_DIR/residual_code_l.npy')
    ap.add_argument('--blocks', type=int, default=0, help='check: only the first N blocks (a quick test)')
    a = ap.parse_args()
    t0 = time.time()
    meta = json.load(open(os.path.join(a.index_dir, 'constructor_insert_item.json')))
    doclens = np.array(meta['item_n_vec_l'], dtype=np.int64); nbit = int(meta['n_bit'])
    cent = np.load(os.path.join(a.index_dir, 'centroid_l.npy'))
    vq_path = os.path.join(a.index_dir, 'vq_code_l.npy'); vq = np.load(vq_path, mmap_mode='r')
    w_stored = np.load(os.path.join(a.index_dir, 'weight_l.npy'))
    emb = open_emb(a.emb)
    n, d = emb.shape
    assert cent.dtype == np.float32 and cent.shape[1] == d and vq.shape == (n,) and int(doclens.sum()) == n
    assert nbit in (1, 2, 4, 8) and meta['n_centroid'] == len(cent) and meta['vec_dim'] == d
    npv = (d + 8 // nbit - 1) // (8 // nbit)
    assert npv * (8 // nbit) == d, 'vec_dim not a multiple of values per byte (padding not handled)'
    print(f'{a.mode} {a.index_dir}: {n} tokens x {d}, {len(doclens)} docs, {len(cent)} centroids, {nbit}-bit, '
          f'{npv} bytes/token, {a.workers} workers', flush=True)

    cut, w, k, n_tok = cutoffs_from_sample(emb, cent, vq, doclens, nbit)
    same = np.array_equal(w, w_stored)
    bitwise = w.tobytes() == w_stored.tobytes()
    print(f'cutoffs: sample {k} docs, {n_tok} tokens; recomputed weight_l equals stored: {same} (bitwise {bitwise}); '
          f'cutoffs strictly increasing: {bool(np.all(np.diff(cut) > 0))}; {time.time() - t0:.0f} s', flush=True)
    if not same:
        print('ERROR: recomputed weights differ from weight_l.npy; the sample or its codes are not the build\'s',
              flush=True)
        sys.exit(2)

    orig = os.path.join(a.index_dir, 'residual_code_l.npy')
    if a.mode == 'check':
        res_path = orig
        r = np.load(res_path, mmap_mode='r')
        assert r.dtype == np.uint8 and r.shape == (n * npv,), (r.dtype, r.shape)
        hdr = io.BytesIO(); np.lib.format.write_array_header_1_0(hdr, np.lib.format.header_data_from_array_1_0(r))
        with open(res_path, 'rb') as f:
            hdr_ok = f.read(len(hdr.getvalue())) == hdr.getvalue() and r.offset == len(hdr.getvalue())
        print(f'header: np.save header v1.0 ({len(hdr.getvalue())} B) equals the stored one: {hdr_ok}', flush=True)
        del r
    else:
        final = a.out or orig
        if os.path.exists(final):
            print(f'{final} exists; nothing to do', flush=True); return
        res_path = final + '.tmp'
        np.lib.format.open_memmap(res_path, mode='w+', dtype=np.uint8, shape=(n * npv,)).flush()
        hdr_ok = True

    G.update(cut=cut, nbit=nbit, npv=npv, cent=cent, mode=a.mode)
    ranges = [(s, min(s + BLOCK, n)) for s in range(0, n, BLOCK)]
    if a.blocks and a.mode == 'check':
        ranges = ranges[:a.blocks]; n = ranges[-1][1]
    t1 = time.time(); nb = nr = done = 0
    with get_context('fork').Pool(a.workers, init, (a.mode, a.emb, vq_path, res_path)) as pool:
        for k_, (s, e, b, rr, dt) in enumerate(pool.imap_unordered(work, ranges, chunksize=1)):
            nb += b; nr += rr; done += e - s
            if rr and nr <= 200:
                print(f'  tokens {s}..{e}: {b} bytes in {rr} tokens differ', flush=True)
            if k_ % 200 == 0 or done == n:
                print(f'  {done}/{n} tokens, {time.time() - t1:.0f} s', flush=True)
    if a.mode == 'restore':
        os.replace(res_path, final)
        print(f'RESULT restore: wrote {final} ({os.path.getsize(final)} B); codes {time.time() - t1:.0f} s, '
              f'total {time.time() - t0:.0f} s with {a.workers} workers', flush=True)
        return
    verdict = 'IDENTICAL' if nb == 0 and hdr_ok else f'{nb} BYTES IN {nr} TOKENS DIFFER (header ok: {hdr_ok})'
    print(f'RESULT check: {n} tokens, {n * npv} code bytes, {verdict}; codes {time.time() - t1:.0f} s, '
          f'total {time.time() - t0:.0f} s with {a.workers} workers', flush=True)
    sys.exit(0 if nb == 0 and hdr_ok else 1)


if __name__ == '__main__':
    main()
