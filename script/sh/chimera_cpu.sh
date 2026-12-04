#!/bin/bash
# Chimera-CPU, the paper's CPU baseline: Chimera's pipeline on the CPU from existing components (RaBitQ-Library v0.7.0's
# AVX-512 refinement and reranking, dense per-document score arrays as Chimera aggregates, documents and IVF leaves in
# document-ID order: the docorder-fastscan index variant; no page-mates, no fill, fixed shortlist, full eight-bit
# reranking). Three blocks per corpus (plans/chimera_cpu.tsv), all at the paper's Recall@100 0.95 settings:
#   dram  Table 4's all-DRAM row: every tier in DRAM, 96 lanes of one thread with hyperthreading on, as MARS's all-DRAM
#         row, at Figure 5's setting
#   ssd   Table 4's all-SSD row (throughput): every tier on SSD, 48 x 1 on the physical cores, the 0.95 and 0.99
#         settings of Table 6's first row (the same process as that row's)
#   mem   Table 4's all-SSD row (peak memory): the 0.95 setting alone in a fresh process
# Protocol as the paper's runs: per corpus, REPS repeats of each block; ssd: the variant's files are rewritten before
# every process. py/chimera_cpu.py takes the median throughput and the largest peak memory over the repeats. (Figure 1a's
# Chimera-CPU bar is measured by script/run.sh figure1.)
#   script/run.sh chimera_cpu [--dataset ...] [--reps N] [--queries N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/chimera_cpu}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-mars}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
for d in $DATASETS; do
    if [ ! -s "$DATA/$d/mars/docorder-fastscan/manifest.json" ]; then
        if [ "${DRY_RUN:-0}" = 1 ]; then echo "# mars/index.sh $d --variant docorder-fastscan"
        else bash "$REPO/mars/index.sh" "$d" --variant docorder-fastscan; fi
    fi
    mkdir -p "$OUT/$d/plans"
    for block in dram ssd mem; do
        # the block's configuration (one per block) and its settings -> plans/<block>.plan
        cfg=$(awk -F'\t' -v d="$d" -v b="$block" -v f="$OUT/$d/plans/$block.plan" '
            !/^#/ && $1 == d && $2 == b { if (!n++) { printf "" > f; print $4 }; print $5 > f }' \
            "$REPO/script/plans/chimera_cpu.tsv")
        [ -n "$cfg" ] || continue
        todo=0; for rep in $(seq 1 "$REPS"); do finished "$OUT/$d/$block-r$rep" || todo=1; done
        [ $todo = 1 ] || continue
        log "chimera_cpu $d $block: $REPS repeats"
        for rep in $(seq 1 "$REPS"); do
            o=$OUT/$d/$block-r$rep
            finished "$o" && continue
            if [ "$block" = ssd ]; then refresh "mars-$d-docorder-fastscan"; fi
            measure "$o" "$d" mars "$cfg" "$OUT/$d/plans/$block.plan"
        done
    done
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/chimera_cpu.py" "$OUT"
