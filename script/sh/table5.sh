#!/bin/bash
# Table 5: throughput and relevance. Per corpus, LEMUR (the fastest in-memory engine) at its fastest setting within
# 0.01 of exact MaxSim's relevance (Success@5 LoTTE, nDCG@10 HotpotQA, MRR@10 MS MARCO, against the corpus's human
# labels), WARP on its own XTR encoder and index (baseline/warp), and all-SSD MARS at the setting that matches or
# exceeds LEMUR's relevance, each at the setting and configuration in plans/table5.tsv.
# Protocol as the paper's run: per corpus, REPS repeats of every process in rotated order; the MARS process
# starts right after its files are rewritten, each baseline after the page cache is dropped. py/table5.py takes each
# cell's median throughput over the repeats and scores the returned documents with py/relevance.py.
#   script/run.sh table5 [--dataset ...] [--system ...] [--reps N] [--queries N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/table5}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-"mars lemur warp"}
for d in $DATASETS; do
    groups=($(plan_groups "$REPO/script/plans/table5.tsv" "$d" "$SYSTEMS" "$OUT/$d/plans"))
    [ ${#groups[@]} -gt 0 ] || continue
    log "table5 $d: ${#groups[@]} processes per repeat, $REPS repeats"
    for rep in $(seq 1 "$REPS"); do
        for g in $(rotate $((rep - 1)) "${groups[@]}"); do
            sys=${g%%-*} cfg=${g#*-}; cfg=${cfg//_//}; o=$OUT/$d/$g-r$rep
            finished "$o" && continue
            if [ "$sys" = mars ] && [[ $cfg != dram* ]]; then refresh "mars-$d-final" "mars-$d-planes"; fi
            measure "$o" "$d" "$sys" "$cfg" "$OUT/$d/plans/$g.plan"
        done
    done
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/table5.py" "$OUT"
