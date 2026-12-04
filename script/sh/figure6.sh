#!/bin/bash
# Figure 6 (Section 7.5): uncertainty-guided reranking in the hybrid by drive count (plans/figure6.tsv), at each
# corpus's Recall@100 0.99 settings (Table 7's), 96 lanes of one thread:
#   drives  the hybrid over the first 1-6 drives (mars/index.sh --drives N builds the 1- to 5-drive copies of the final
#           index and its planes) for two arms: v4, a fixed shortlist with full eight-bit residuals (config hybrid+full8),
#           and v6, MARS (adaptive shortlist, progressive reranking; config hybrid). Protocol as the paper's run:
#           REPS repeats; in each, the drive counts in rotated order, each copy's files rewritten before its processes. Median throughput over the repeats.
#   dram    v6's setting with every tier in DRAM (config dram, progressive reranking from the planes):
#           the figure's dash-dotted line, the hybrid's upper bound. REPS repeats.
# PARTS (default "drives dram") picks the parts; the drive part needs DRIVES with six drives (or as many as it lists:
# the counts above it are skipped) and about 5 x 150 GB per corpus for the copies (shared with figure8).
#   script/run.sh figure6 [--dataset ...] [--reps N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/figure6}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-mars}
PARTS=${PARTS:-"drives dram"}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
P=$REPO/script/plans/figure6.tsv
ndrives=$(echo $DRIVES | wc -w | tr -d " ")
for d in $DATASETS; do
    mkdir -p "$OUT/$d/plans"
    # cells: "part arm config n" per line; plans/<part>-<arm>-<n>.plan holds its setting
    cells=$(awk -F'\t' -v d="$d" -v dir="$OUT/$d/plans" '!/^#/ && $1 == d {
        print $6 > (dir "/" $2 "-" $3 "-" $5 ".plan"); print $2, $3, $4, $5 }' "$P")
    if [[ " $PARTS " == *" drives "* ]]; then
        counts=$(echo "$cells" | awk -v m="$ndrives" '$1 == "drives" && $4 < m { print $4 }' | sort -un)
        for n in $counts; do
            if [ "${DRY_RUN:-0}" = 1 ]; then echo "# mars/index.sh $d --drives $n"
            else bash "$REPO/mars/index.sh" "$d" --drives "$n"; fi
        done
        for rep in $(seq 1 "$REPS"); do
            for n in $(rotate $((rep - 1)) $ndrives $counts); do
                cn=$n; [ "$n" = "$ndrives" ] && cn=6  # all of DRIVES stands for the paper's six
                todo=0
                while read -r part arm cfg pn; do
                    [ "$part" = drives ] && [ "$pn" = "$cn" ] || continue
                    finished "$OUT/$d/drives-$arm-$cn-r$rep" || todo=1
                done <<< "$cells"
                [ $todo = 1 ] || continue
                names="mars-$d-final mars-$d-planes"; [ "$n" = "$ndrives" ] || names="mars-$d-final-d$n mars-$d-planes-d$n"
                refresh $names
                while read -r part arm cfg pn; do
                    [ "$part" = drives ] && [ "$pn" = "$cn" ] || continue
                    measure "$OUT/$d/drives-$arm-$cn-r$rep" "$d" mars "$cfg" "$OUT/$d/plans/drives-$arm-$cn.plan"
                done <<< "$cells"
            done
        done
    fi
    if [[ " $PARTS " == *" dram "* ]]; then
        for rep in $(seq 1 "$REPS"); do
            while read -r part arm cfg pn; do
                [ "$part" = dram ] || continue
                measure "$OUT/$d/dram-$arm-r$rep" "$d" mars "$cfg" "$OUT/$d/plans/dram-$arm-$pn.plan"
            done <<< "$cells"
        done
    fi
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/figure6.py" "$OUT"
