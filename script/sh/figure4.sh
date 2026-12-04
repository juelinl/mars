#!/bin/bash
# Figure 4: throughput against Recall@10 and Recall@100 (from 0.85) on the three corpora, for MARS (all DRAM with
# progressive reranking, hybrid, all SSD) and the five baselines. Each curve is a system's Pareto front (the fastest
# point at each recall) over the points it ran; plans/figure4.tsv holds every point the paper's figure draws (387
# settings, each at the configuration it was measured at), so the experiment reruns exactly those.
# Protocol as the paper's runs: per corpus, REPS repeats (default 1: most of the paper's baseline points are single
# runs; MARS's are medians of three, REPS=3); a repeat runs each (system, configuration) once, as its own process over
# all evaluation queries, in rotated order; every MARS process with a tier on SSD starts right after its files are
# rewritten. py/figure4.py takes each point's median over the repeats.
# IGP's points from its four-bit index (9 of 38) need that index (baseline/igp/index.sh DATASET --bits 4
# [--download]); without it they are skipped, and IGP's curve has its eight-bit points only.
#   script/run.sh figure4 [--dataset ...] [--system ...] [--reps N] [--queries N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/figure4}; REPS=${REPS:-1}; SYSTEMS=${SYSTEMS:-"mars lemur emvb gem igp plaid"}
for d in $DATASETS; do
    groups=()
    for g in $(plan_groups "$REPO/script/plans/figure4.tsv" "$d" "$SYSTEMS" "$OUT/$d/plans"); do
        if [ "$g" = igp-4bit_T16 ] || [ "$g" = igp-4bit_T48 ]; then
            i4=$DATA/$d/igp/$(bash "$REPO/baseline/igp/search.sh" --index-name "$d" 4)
            if [ "${DRY_RUN:-0}" != 1 ] && [ ! -d "$i4" ]; then
                log "figure4 $d: no IGP four-bit index ($i4), its $(grep -c . "$OUT/$d/plans/$g.plan") points skipped" \
                    "(baseline/igp/index.sh $d --bits 4 [--download])"
                continue
            fi
        fi
        groups+=("$g")
    done
    [ ${#groups[@]} -gt 0 ] || continue
    log "figure4 $d: ${#groups[@]} processes per repeat, $REPS repeats"
    for rep in $(seq 1 "$REPS"); do
        for g in $(rotate $((rep - 1)) "${groups[@]}"); do
            sys=${g%%-*} cfg=${g#*-}; cfg=${cfg//_//}; o=$OUT/$d/$g-r$rep
            finished "$o" && continue
            if [ "$sys" = mars ] && [[ $cfg != dram* ]]; then refresh "mars-$d-final" "mars-$d-planes"; fi
            measure "$o" "$d" "$sys" "$cfg" "$OUT/$d/plans/$g.plan"
        done
    done
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/figure4.py" "$OUT"
