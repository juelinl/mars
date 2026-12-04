#!/bin/bash
# Section 7.7: unseen queries. All-SSD MARS at the settings selected on held-out query set 1 for Recall@100 0.95 and 0.98,
# measured on the disjoint held-out set 2 (plans/unseen.tsv): Recall@100 on set 2. The selection rule: the fastest
# setting of the grid whose set-1 Recall@100 exceeds the target by at least two standard errors (plans/README.md).
# The settings are frozen; this experiment measures them.
# Protocol as the paper's run: per corpus, REPS processes, each over both settings (in rotated order), on
# freshly rewritten files; py/unseen.py takes each setting's median Recall@100 over the repeats.
#   script/run.sh unseen [--dataset ...] [--reps N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/unseen}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-mars}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
export QSET=heldout2  # every search.sh and summary: held-out set 2's queries and ground truth
for d in $DATASETS; do
    rows=($(awk -F'\t' -v d="$d" '!/^#/ && $1 == d { print NR }' "$REPO/script/plans/unseen.tsv"))
    [ ${#rows[@]} -gt 0 ] || continue
    [ "${DRY_RUN:-0}" = 1 ] || fetch_heldout "$d"
    mkdir -p "$OUT/$d/plans"
    log "unseen $d: $REPS processes"
    for rep in $(seq 1 "$REPS"); do
        finished "$OUT/$d/mars-ssd-r$rep" && continue
        for r in $(rotate $((rep - 1)) "${rows[@]}"); do sed -n "${r}p" "$REPO/script/plans/unseen.tsv" | cut -f5; done \
            > "$OUT/$d/plans/r$rep.plan"
        refresh "mars-$d-final" "mars-$d-planes"
        measure "$OUT/$d/mars-ssd-r$rep" "$d" mars ssd "$OUT/$d/plans/r$rep.plan"
    done
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/unseen.py" "$OUT"
