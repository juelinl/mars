#!/usr/bin/env python3
"""Tables 2 and 3 from the corpus files (no search runs), beside the paper's values:
  Table 2: storage for 128-dimensional document embeddings (GiB, 2^30 bytes): one FP32 vector per document (documents x
           128 x 4 bytes) and one 8-bit vector per token (tokens x 128 bytes; the codes, without per-token scales)
  Table 3: documents and tokens (raw/doclens.bin), evaluation queries (HotpotQA: the BEIR test split) and held-out
           sets 1 and 2 (raw/heldout, raw/heldout2)
Writes OUT/table2.tsv.
    python3 script/py/table2.py OUT
"""
import os, struct, sys
import reference

OUT = sys.argv[1]
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("DATA", os.path.join(HERE, "..", "..", "dataset"))
NAMES = {"lotte": "LoTTE", "hotpot": "HotpotQA", "msmarco": "MS MARCO"}
ref = {r["dataset"]: r for r in reference.values("table2")}  # the paper's values
PAPER2 = {d: (r["fp32_doc_gib"], r["int8_token_gib"]) for d, r in ref.items()}
PAPER3 = {d: (r["documents"], r["tokens"], int(r["eval_queries"]), int(r["heldout1"]), int(r["heldout2"]))
          for d, r in ref.items()}


def count(path):  # the leading int32 of a doclens or queries file
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        return struct.unpack("<i", f.read(4))[0]


def tokens(path):
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        m = struct.unpack("<i", f.read(4))[0]
        return sum(struct.unpack(f"<{m}i", f.read(4 * m)))


tsv = [("dataset", "fp32_doc_gib", "int8_token_gib", "documents", "tokens", "eval_queries", "heldout1", "heldout2")]
print("Table 2: storage for 128-dimensional document embeddings (GiB; paper in parentheses)")
print(f"  {'':10s}{'one FP32 vector per document':>32s}{'one 8-bit vector per token':>30s}")
rows3 = []
for d, name in NAMES.items():
    r = f"{DATA}/{d}/raw"
    m, n = count(f"{r}/doclens.bin"), tokens(f"{r}/doclens.bin")
    if m is None:
        continue
    q = count(f"{r}/test/queries.bin" if d == "hotpot" else f"{r}/queries.bin")
    h1, h2 = count(f"{r}/heldout/queries.bin"), count(f"{r}/heldout2/queries.bin")
    fp32, int8 = m * 128 * 4 / 2**30, n * 128 / 2**30
    print(f"  {name:10s}{f'{fp32:.1f} ({PAPER2[d][0]})':>32s}{f'{int8:.1f} ({PAPER2[d][1]})':>30s}")
    rows3.append((name, m, n, q, h1, h2, PAPER3[d]))
    tsv.append((d, f"{fp32:.3f}", f"{int8:.3f}", str(m), str(n), str(q), str(h1), str(h2)))
print("\nTable 3: corpora and query sets (paper in parentheses)")
print(f"  {'':10s}{'Docs':>16s}{'Tokens':>16s}{'Evaluation':>18s}{'Held-out set 1/2':>24s}")
for name, m, n, q, h1, h2, p in rows3:
    print(f"  {name:10s}{f'{m / 1e6:.2f} M ({p[0]})':>16s}{f'{n / 1e6:.0f} M ({p[1]})':>16s}"
          f"{f'{q:,} ({p[2]:,})' if q else '-':>18s}{f'{h1:,}/{h2:,} ({p[3]:,}/{p[4]:,})' if h1 and h2 else '-':>24s}")
with open(f"{OUT}/table2.tsv", "w") as f:
    f.writelines("\t".join(r) + "\n" for r in tsv)
print(f"\nwrote {OUT}/table2.tsv")
