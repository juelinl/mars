"""Restore (or check) a PLAID index's compressed residuals from the token embeddings and the stored codes.

The data store keeps PLAID's indexes without their <i>.residuals.pt files, which take 95% of the space and are a
deterministic function of the embeddings, the centroids, the bucket cutoffs and the codes (baseline/plaid/index.sh
--download restores them). This
mirrors ColBERT's ResidualCodec.compress (as run on the GPU at build time): residual = half(emb) - half(centroid[code])
(an IEEE fp16 subtraction: numpy computes the exact difference rounded to fp16), torch.bucketize(residual.float(),
bucket_cutoffs), then each value's nbits bits (v >> arange(nbits)) & 1 packed MSB-first per row. Checked byte for byte
against the original residuals of LoTTE, HotpotQA and MS MARCO (4- and 8-bit), Wikipedia and MS MARCO v2 (8-bit).

usage: python restore_residuals.py restore|check INDEX_DIR EMB [WORKERS]
  EMB      the corpus's token embeddings: an N x 128 float16/float32 .npy (wiki, msmarco2: raw/emb.npy), or a
           header file (int32 N, int32 D, then float32 values: emb.bin; float16 values: emb.f16.bin)
  restore  writes each missing <i>.residuals.pt (an existing one is left alone; written under INDEX_DIR/.restore-tmp/, then renamed),
           byte-identical to the original file
  check    recomputes every chunk and compares with the stored <i>.residuals.pt
Needs numpy and torch (PLAID's environment). Memory: about 8 GB per worker on Wikipedia's 3 M-row chunks.
"""
import glob, json, os, sys, time
from multiprocessing import Pool

import numpy as np
import torch

MODE, IDX, DATA = sys.argv[1], sys.argv[2], sys.argv[3]
W = int(sys.argv[4]) if len(sys.argv) > 4 else 8
assert MODE in ('restore', 'check'), __doc__
torch.set_num_threads(1)
if DATA.endswith('.npy'):
    EMB = np.load(DATA, mmap_mode='r')
else:
    N0, D0 = np.fromfile(DATA, dtype=np.int32, count=2)
    dt = np.float16 if DATA.endswith('.f16.bin') else np.float32
    EMB = np.memmap(DATA, dtype=dt, mode='r', offset=8, shape=(int(N0), int(D0)))
CENT = torch.load(os.path.join(IDX, 'centroids.pt'), map_location='cpu').half().numpy()
CUT, _ = torch.load(os.path.join(IDX, 'buckets.pt'), map_location='cpu')
NBITS = int(round(np.log2(CUT.numel() + 1)))
BITS = np.arange(NBITS, dtype=np.uint8)


def residuals(i):
    md = json.load(open(os.path.join(IDX, f'{i}.metadata.json')))
    off, n = md['embedding_offset'], md['num_embeddings']
    codes = torch.load(os.path.join(IDX, f'{i}.codes.pt'), map_location='cpu').numpy().astype(np.int64)
    assert len(codes) == n, (i, len(codes), n)
    res16 = np.asarray(EMB[off:off + n]).astype(np.float16) - CENT[codes]
    b = torch.bucketize(torch.from_numpy(res16).float(), CUT).to(torch.uint8).numpy()
    return n, np.packbits(((b[..., None] >> BITS) & 1).reshape(n, -1), axis=1)


def one(i):
    t0 = time.time()
    path = os.path.join(IDX, f'{i}.residuals.pt')
    if MODE == 'restore' and os.path.exists(path):
        return i, 0, 0, 'kept', time.time() - t0
    n, packed = residuals(i)
    if MODE == 'restore':
        # torch.save names the archive inside the file after the file name (0.residuals.pt -> 0.residuals/...), so
        # the temporary file keeps the final name in a side directory: the restored file is then byte-identical.
        tmp = os.path.join(IDX, '.restore-tmp', os.path.basename(path))
        os.makedirs(os.path.dirname(tmp), exist_ok=True)
        torch.save(torch.from_numpy(packed), tmp)
        os.replace(tmp, path)
        return i, n, 0, 'written', time.time() - t0
    orig = torch.load(path, map_location='cpu').numpy()
    bad = int((orig != packed).any(axis=1).sum()) if orig.shape == packed.shape else n
    return i, n, bad, 'checked', time.time() - t0


if __name__ == '__main__':
    chunks = sorted(int(os.path.basename(p).split('.')[0]) for p in glob.glob(os.path.join(IDX, '*.codes.pt')))
    print(f'{MODE} {IDX}: {len(chunks)} chunks, nbits {NBITS}, centroids {CENT.shape}, embeddings {EMB.shape}', flush=True)
    t0 = time.time(); rows = bad = done = 0
    with Pool(W) as p:
        for i, n, b, what, dt in p.imap_unordered(one, chunks):
            rows += n; bad += b; done += 1
            if b or done % 50 == 0 or done == len(chunks):
                print(f'  chunk {i} {what}: {n} rows, {b} rows differ, {dt:.1f} s  [{done}/{len(chunks)}]', flush=True)
    if MODE == 'restore' and os.path.isdir(os.path.join(IDX, '.restore-tmp')):
        os.rmdir(os.path.join(IDX, '.restore-tmp'))
    verdict = ('IDENTICAL' if bad == 0 else f'{bad} ROWS DIFFER') if MODE == 'check' else 'restored'
    print(f'RESULT {MODE}: {len(chunks)} chunks, {rows} rows, {verdict}; {time.time() - t0:.0f} s with {W} workers', flush=True)
    sys.exit(1 if bad else 0)
