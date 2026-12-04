#!/bin/bash
# Table 4: throughput (QPS) and peak memory (GiB) at Recall@100 >= 0.95 for MARS in its three placements (all DRAM
# with progressive reranking, hybrid, all SSD) and the five in-memory baselines, on the three corpora. Every cell runs
# the configuration in plans/table4.tsv: the setting the paper reports and the concurrency it was measured at, alone in
# its own process, so its peak memory is that setting's. (Chimera-CPU's two rows: script/run.sh chimera_cpu; the
# report adds them when their results exist.)
# Protocol (as the paper's runs): per corpus, REPS repeats; a repeat runs each cell once, as its own process over all
# evaluation queries, starting one position later in the list than the previous repeat. Every MARS process with a tier
# on SSD starts right after the files it reads are rewritten; every baseline process after the page cache is dropped.
# py/table4.py takes each cell's median throughput and largest peak memory over the repeats.
#   script/run.sh table4 [--dataset ...] [--system ...] [--reps N] [--queries N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/table4}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-"mars lemur emvb gem igp plaid"}
for d in $DATASETS; do
    groups=($(plan_groups "$REPO/script/plans/table4.tsv" "$d" "$SYSTEMS" "$OUT/$d/plans"))
    [ ${#groups[@]} -gt 0 ] || continue
    log "table4 $d: ${#groups[@]} processes per repeat, $REPS repeats"
    for rep in $(seq 1 "$REPS"); do
        for g in $(rotate $((rep - 1)) "${groups[@]}"); do
            sys=${g%%-*} cfg=${g#*-}; cfg=${cfg//_//}; o=$OUT/$d/$g-r$rep
            finished "$o" && continue
            if [ "$sys" = mars ] && [[ $cfg != dram* ]]; then refresh "mars-$d-final" "mars-$d-planes"; fi
            measure "$o" "$d" "$sys" "$cfg" "$OUT/$d/plans/$g.plan"
        done
    done
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/table4.py" "$OUT"
