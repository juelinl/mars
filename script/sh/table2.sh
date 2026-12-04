#!/bin/bash
# Tables 2 and 3: storage for 128-dimensional document embeddings (one FP32 vector per document; one 8-bit vector per
# token) and the corpora and query sets. No search runs: py/table2.py counts documents and tokens (raw/doclens.bin)
# and queries (the evaluation set and held-out sets 1 and 2) in the corpus files under dataset/ (fetched here if
# missing: document lengths and queries only, not the embeddings).
#   script/run.sh table2 [--dataset ...] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/table2}; mkdir -p "$OUT"
if [ "${DRY_RUN:-0}" = 1 ]; then echo "# py/table2.py $OUT (counts from $DATA/<d>/raw)"; exit 0; fi
for d in $DATASETS; do fetch_raw "$d" queries; fetch_heldout "$d"; done
python3 "$REPO/script/py/table2.py" "$OUT"
