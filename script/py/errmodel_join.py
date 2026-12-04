#!/usr/bin/env python3
"""Table 7's queries: held-out set 1 (where the error models are fitted) followed by set 2 (where they are measured),
as one query file and one ground truth, so that one replay covers both.
    errmodel_join.py SET1_DIR SET2_DIR OUT_DIR
Each set directory holds queries.bin and gt.tsv (raw/heldout, raw/heldout2). Writes OUT_DIR/queries.bin, gt.tsv (set 2's
query numbers shifted by set 1's count) and split.txt ("<set 1 count> <set 2 count>").
"""
import os, sys
import numpy as np

a, b, out = sys.argv[1:4]
os.makedirs(out, exist_ok=True)
heads, bodies = [], []
for d in (a, b):
    h = np.fromfile(f"{d}/queries.bin", dtype="<i4", count=3)
    heads.append(h); bodies.append(np.fromfile(f"{d}/queries.bin", dtype="<f4", offset=12))
    assert bodies[-1].size == h[0] * h[1] * h[2], f"{d}/queries.bin: size does not match its header"
assert (heads[0][1:] == heads[1][1:]).all(), "the sets' token counts or dimensions differ"
n1, n2 = int(heads[0][0]), int(heads[1][0])
with open(f"{out}/queries.bin", "wb") as f:
    np.array([n1 + n2, heads[0][1], heads[0][2]], dtype="<i4").tofile(f)
    for body in bodies:
        body.tofile(f)
with open(f"{out}/gt.tsv", "w") as f:
    for shift, d in ((0, a), (n1, b)):
        for line in open(f"{d}/gt.tsv"):
            q, rest = line.split("\t", 1)
            f.write(f"{int(q) + shift}\t{rest}")
with open(f"{out}/split.txt", "w") as f:
    f.write(f"{n1} {n2}\n")
print(f"{out}: {n1} + {n2} queries")
