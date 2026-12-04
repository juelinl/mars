#!/bin/bash
# Figure 5 (and Section 7.3's kernel comparisons): all-DRAM query time at each corpus's Recall@100 0.95 setting
# (Figure 1a's, plans/figure5.tsv) for three scoring kernels x three reductions:
#   kernels     AVX-512 (RaBitQ-Library v0.7.0's, on the fastscan index variant), VNNI, AMX (MARS's)
#   reductions  merge (the sorted-list merge, --reduce merge), dense (arrays indexed by document ID), part (MARS's
#               partitioned reduction)
# Every run: hyperthreading off, one lane of one thread per physical core (one query per core), --profile, no fill,
# full eight-bit reranking, every evaluation query. Protocol as the paper's run: per corpus, REPS repeats of
# the nine processes in rotated order. py/figure5.py takes each bar's mean query time and merge time (mean over the
# queries, then the repeats) and the throughput (mean over the repeats). The first run builds the fastscan variant of
# each corpus's index. Hyperthreading is switched off for the experiment and back on after it (SMT=keep leaves it).
# (The paper's run also measured LEMUR for Figure 1a; that bar comes with the figure1 experiment.)
#   script/run.sh figure5 [--dataset ...] [--reps N] [--queries N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/figure5}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-mars}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
mkdir -p "$OUT/plans"
for d in $DATASETS; do
    if [ ! -s "$DATA/$d/mars/fastscan/manifest.json" ]; then
        if [ "${DRY_RUN:-0}" = 1 ]; then echo "# mars/index.sh $d --variant fastscan"
        else bash "$REPO/mars/index.sh" "$d" --variant fastscan; fi
    fi
done
if [ "$SMT" = switch ]; then smt off; fi
for d in $DATASETS; do
    arms=($(awk -F'\t' -v d="$d" -v f="$OUT/plans/$d.plan" '!/^#/ && $1 == d && !seen[$2]++ { print $2; print $5 > f }' \
        "$REPO/script/plans/figure5.tsv"))
    [ ${#arms[@]} -gt 0 ] || continue
    sort -u "$OUT/plans/$d.plan" -o "$OUT/plans/$d.plan"
    log "figure5 $d: ${#arms[@]} processes per repeat, $REPS repeats"
    for rep in $(seq 1 "$REPS"); do
        for arm in $(rotate $((rep - 1)) "${arms[@]}"); do
            cfg=$(awk -F'\t' -v d="$d" -v a="$arm" '!/^#/ && $1 == d && $2 == a { print $4; exit }' "$REPO/script/plans/figure5.tsv")
            measure "$OUT/$d-$arm-r$rep" "$d" mars "$cfg" "$OUT/plans/$d.plan"
        done
    done
done
if [ "$SMT" = switch ]; then smt on; fi
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/figure5.py" "$OUT"
