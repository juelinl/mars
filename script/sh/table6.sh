#!/bin/bash
# Table 6: throughput with every tier on SSD as MARS's techniques are added one at a time, relative to the first row
# (Chimera-CPU), at Recall@100 0.95 and 0.99 on the three corpora (plans/table6.tsv). Each row adds one technique to
# the row above:
#   Chimera-CPU (existing components)  RaBitQ-Library's AVX-512 kernels, dense arrays, document-ID order (the
#                                      docorder-fastscan variant), no page-mates, no fill, fixed shortlist, full
#                                      eight-bit reranking
#   + AMX, partitioned reduction       MARS's CPU execution (the docorder variant)
#   + similarity order                 the final index (documents and leaves placed by similarity)
#   + page-mates
#   + missing-token fill
#   + adaptive shortlist               C_shortlist in place of a fixed shortlist
#   + progressive reranking            the planes index: MARS's default configuration
# Every cell runs its frozen setting (the fastest setting of the paper's per-cell search reaching the target in all
# three repeats), all 48 lanes of one thread on the physical cores (search.sh's percore option). One process per row,
# over the row's two settings.
# Protocol as the paper's run: per corpus, REPS repeats; at the start of a repeat every index's files are
# rewritten, then the rows run once each, starting one row later than in the previous repeat. py/table6.py takes each
# cell's median over the repeats. The first two rows need the docorder-fastscan and docorder variants of each corpus's
# index (built here if missing).
#   script/run.sh table6 [--dataset ...] [--reps N] [--queries N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/table6}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-mars}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
for d in $DATASETS; do
    for v in docorder-fastscan docorder; do
        [ -s "$DATA/$d/mars/$v/manifest.json" ] && continue
        if [ "${DRY_RUN:-0}" = 1 ]; then echo "# mars/index.sh $d --variant $v"
        else bash "$REPO/mars/index.sh" "$d" --variant "$v"; fi
    done
    o=$OUT/$d/ssd; mkdir -p "$o/plans"
    # the rows in the table's order: plans/row<i>.plan holds row i's settings; prints "row<i> CONFIG"
    rows=($(awk -F'\t' -v d="$d" -v dir="$o/plans" '
        !/^#/ && $1 == d && $2 == "ssd" {
            if (!($6 in row)) { row[$6] = "row" (++n); print row[$6], $4 }
            print $5 > (dir "/" row[$6] ".plan")
        }' "$REPO/script/plans/table6.tsv"))
    n=$((${#rows[@]} / 2))
    log "table6 $d: $n processes per repeat, $REPS repeats"
    for rep in $(seq 1 "$REPS"); do
        order=$(rotate $((rep - 1)) $(seq 0 $((n - 1))))
        todo=0; for i in $order; do finished "$o/${rows[$((2 * i))]}-r$rep" || todo=1; done
        [ $todo = 1 ] || continue
        refresh "mars-$d-final" "mars-$d-planes" "mars-$d-docorder" "mars-$d-docorder-fastscan"
        for i in $order; do
            r=${rows[$((2 * i))]} cfg=${rows[$((2 * i + 1))]}
            finished "$o/$r-r$rep" || measure "$o/$r-r$rep" "$d" mars "$cfg" "$o/plans/$r.plan"
        done
    done
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/table6.py" "$OUT"
