#!/usr/bin/env python3
"""Rebuild a raw fp32 embedding file from its lossless fp16 copy in the data store (every value of the original is
exactly representable in float16): the 8-byte header verbatim, then the float16 payload widened to float32. The fp32
file's SHA-256 must equal the original's (recorded in <fp16>.json as sha256_fp32), else the output is removed and
the script fails.
    python3 f16_to_f32.py EMB_F16 OUT_FP32
"""
import hashlib, json, os, sys, time
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
meta = json.load(open(src + ".json"))
hdr_bytes = meta["header_bytes"]
h32, h16 = hashlib.sha256(), hashlib.sha256()
t0 = time.time()
CH = 64 << 20  # values per chunk
with open(src, "rb") as f, open(dst + ".part", "wb") as g:
    hdr = f.read(hdr_bytes)
    h16.update(hdr), h32.update(hdr), g.write(hdr)
    while True:
        buf = f.read(2 * CH)
        if not buf:
            break
        h16.update(buf)
        out = np.frombuffer(buf, dtype="<f2").astype("<f4").tobytes()
        h32.update(out)
        g.write(out)
ok = h16.hexdigest() == meta["sha256_fp16"] and h32.hexdigest() == meta["sha256_fp32"] and \
    os.path.getsize(dst + ".part") == meta["source_bytes"]
if not ok:
    os.remove(dst + ".part")
    sys.exit(f"CHECKSUM MISMATCH {src}: fp16 {h16.hexdigest()} fp32 {h32.hexdigest()}")
os.replace(dst + ".part", dst)
print(f"{dst}: {meta['source_bytes']} bytes, sha256 {meta['sha256_fp32'][:16]}... verified in {time.time() - t0:.0f} s")
