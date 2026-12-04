#!/bin/bash
# Table 7: reranking in the hybrid (residuals on SSD, 96 lanes of one thread) at Recall@100 >= 0.99, each row adding one
# technique (plans/table7.tsv): a fixed-length shortlist with full eight-bit reranking; + the adaptive shortlist
# (C_shortlist in place of the fixed length); + progressive reranking (the planes index). Each row runs its frozen
# setting, the fastest of the paper's per-row search reaching the target in all three repeats.
# Protocol as the paper's run: per corpus, REPS repeats; in each, the index's files are rewritten once, then
# the rows run in order (reversed in every second repeat). py/table7.py takes each row's mean SSD MB per query and
# median throughput over the repeats.
#   script/run.sh table7 [--dataset ...] [--reps N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/table7}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-mars}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
for d in $DATASETS; do
    o=$OUT/$d; mkdir -p "$o/plans"
    rows=($(awk -F'\t' -v d="$d" -v dir="$o/plans" '!/^#/ && $1 == d {
        r = "row" (++n); print $5 > (dir "/" r ".plan"); print r, $4 }' "$REPO/script/plans/table7.tsv"))
    [ ${#rows[@]} -gt 0 ] || continue
    n=$((${#rows[@]} / 2))
    log "table7 $d: $n processes per repeat, $REPS repeats"
    for rep in $(seq 1 "$REPS"); do
        order=$(seq 0 $((n - 1))); [ $((rep % 2)) = 0 ] && order=$(echo "$order" | sort -rn)
        todo=0; for i in $order; do finished "$o/${rows[$((2 * i))]}-r$rep" || todo=1; done
        [ $todo = 1 ] || continue
        refresh "mars-$d-final" "mars-$d-planes"
        for i in $order; do
            r=${rows[$((2 * i))]} cfg=${rows[$((2 * i + 1))]}
            finished "$o/$r-r$rep" || measure "$o/$r-r$rep" "$d" mars "$cfg" "$o/plans/$r.plan"
        done
    done
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/table7.py" "$OUT"
