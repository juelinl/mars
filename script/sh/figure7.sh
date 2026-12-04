#!/bin/bash
# Figure 7: error models of MARS's two read decisions on held-out queries: models fitted and settings chosen on held-out
# set 1, everything reported on set 2, at each corpus's all-DRAM 0.95 setting (plans/figure7.tsv). Two replays per
# corpus over both sets (one query file, set 1 then set 2), one query at a time:
#   kr   every refined candidate reranked at eight bits, each candidate's refinement and eight-bit scores and V (as the
#        deployed adaptive shortlist computes it) written out (--dump-shortlist): one-bit calibration and the
#        shortlisting rules at matched recall
#   cov  the deployed adaptive shortlist, every shortlisted document's high-plane winners and scores and its eight-bit
#        score written out (--dump-intervals, --progressive-split 4 --progressive-audit): high-plane calibration and the
#        Equation 9 replays for low-bit reads at matched recall
# The paper ran the replays with the VNNI kernels (KERNELS_FIGURE7, default vnni). py/em25.py (the paper's analysis)
# writes <d>/em25-kr.txt and em25-cov.txt; py/figure7.py turns them into the figure's numbers beside the paper's.
# The kr replay takes 40-55 min per corpus at 24 threads, cov a few minutes; the dumps (0.3-9 GB per corpus) stay in
# OUT for re-analysis (KEEP=0 deletes them after the analysis). --queries does not apply.
#   script/run.sh figure7 [--dataset ...] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/figure7}; SYSTEMS=${SYSTEMS:-mars}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
unset NQ
for d in $DATASETS; do
    o=$OUT/$d; mkdir -p "$o"
    # set 1 then set 2 as one query file: one replay covers both
    if [ "${DRY_RUN:-0}" = 1 ]; then
        echo "# errmodel_join.py $DATA/$d/raw/heldout $DATA/$d/raw/heldout2 $o"
    else
        fetch_heldout "$d"
        [ -s "$o/split.txt" ] || python3 "$PY/errmodel_join.py" "$DATA/$d/raw/heldout" "$DATA/$d/raw/heldout2" "$o" >&2
    fi
    for dump in kr cov; do
        line=$(awk -F'\t' -v d="$d" -v k="$dump" '!/^#/ && $1 == d && $2 == k' "$REPO/script/plans/figure7.tsv")
        IFS=$'\t' read -r _ _ cfg row _ <<< "$line"
        echo "$row" > "$o/$dump.plan"
        if [ "${DRY_RUN:-0}" = 1 ]; then
            echo "# $d $dump replay"
            KERNELS=${KERNELS_FIGURE7:-vnni} QUERIES=$o/queries.bin DUMP=$o/$dump.bin bash "$REPO/mars/search.sh" "$d" "$cfg" "$o/$dump.plan"
            continue
        fi
        if [ ! -f "$o/$dump.done" ]; then
            log "figure7 $d: $dump replay"
            KERNELS=${KERNELS_FIGURE7:-vnni} QUERIES=$o/queries.bin DUMP=$o/$dump.bin \
                bash "$REPO/mars/search.sh" "$d" "$cfg" "$o/$dump.plan" > "$o/$dump.out" 2> "$o/$dump.err" ||
                die "$d: $dump replay (see $o/$dump.err)"
            touch "$o/$dump.done"
        fi
    done
    [ "${DRY_RUN:-0}" = 1 ] && continue
    for part in kr cov; do
        [ -s "$o/em25-$part.txt" ] && continue
        log "figure7 $d: $part analysis"
        OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u "$PY/em25.py" "$o" --part $part > "$o/em25-$part.txt" 2>&1 ||
            die "$d: $part analysis (see $o/em25-$part.txt)"
    done
    [ "${KEEP:-1}" = 1 ] || rm -f "$o/kr.bin" "$o/cov.bin"
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/figure7.py" "$OUT"
