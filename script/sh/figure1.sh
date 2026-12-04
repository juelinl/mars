#!/bin/bash
# Figure 1, MS MARCO at Recall@100 >= 0.95 (plans/figure1.tsv):
#   (a) CPU time per query and stage with the index in DRAM, one query per core (hyperthreading off, one lane or
#       worker of one thread per physical core), for LEMUR (48 one-thread workers, its stage timers), Chimera-CPU
#       (RaBitQ-Library's AVX-512 kernels, dense arrays, document-ID order) and MARS (AMX, partitioned reduction),
#       each at its Figure 1a setting, --profile; three rotated repeats
#   (b) the read rate MARS's all-DRAM throughput would need with every tier on SSD: its all-DRAM throughput (96 x 1,
#       full eight-bit reranking, the all-DRAM 0.95 setting) times the bytes per query and tier it reads with every tier
#       on SSD at the same setting (full eight-bit reranking; deterministic); beside the drives' peak read rate (fio,
#       1 MiB O_DIRECT reads of MARS's files on every drive at once; the paper: 26.4 GB/s)
# Hyperthreading is switched off for panel (a) and back on after it (SMT=keep leaves it). The Chimera-CPU process needs
# the docorder-fastscan index variant (built here if missing). py/figure1.py prints every bar beside the paper's.
#   script/run.sh figure1 [--system ...] [--reps N] [--queries N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/figure1}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-"mars lemur"}
d=msmarco
[[ " $DATASETS " == *" $d "* ]] || { log "figure1: MS MARCO only, not in DATASETS"; exit 0; }

# drive_peak OUT: fio reads the files of MARS's final MS MARCO index on every drive at once, in random 1 MiB O_DIRECT
# reads (four jobs of 32 reads in flight per drive, 20 s) -> OUT.json (fio's report; read.bw_bytes). Every read of
# 32 KiB or more reaches a drive's peak.
drive_peak() {
    local cmd=($SUDO fio --readonly --direct=1 --ioengine=io_uring --rw=randread --bs=1m --iodepth=32 --numjobs=4
               --time_based --runtime=20 --ramp_time=3 --group_reporting --output-format=json --output="$1.json") x
    while IFS= read -r x; do
        cmd+=(--name="$(basename "$(dirname "$x")")" --opendir="$x")
    done < <(tier_dirs "mars-$d-final")
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "# $(basename "$1")"; printf '%q ' "${cmd[@]}"; echo; return; fi
    "${cmd[@]}" > "$1.log" 2>&1 || log "figure1: fio failed (see $1.log)"
    sed -i -n '/^{/,$p' "$1.json"  # fio writes notes (files added) before its report
    log "figure1: drives' peak read rate $(python3 -c "import json, sys; print(round(json.load(open(sys.argv[1]))['jobs'][0]['read']['bw_bytes'] / 1e9, 2))" "$1.json" 2>/dev/null) GB/s"
}

mkdir -p "$OUT/$d/plans"
if [[ " $SYSTEMS " == *" mars "* ]] && [ ! -s "$DATA/$d/mars/docorder-fastscan/manifest.json" ]; then
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "# mars/index.sh $d --variant docorder-fastscan"
    else bash "$REPO/mars/index.sh" "$d" --variant docorder-fastscan; fi
fi
# cells: "panel system config group" per line; plans/<group>.plan holds the cell's setting
cells=$(awk -F'\t' -v d="$d" -v sys=" $SYSTEMS " -v dir="$OUT/$d/plans" '!/^#/ && $1 == d && index(sys, " " $3 " ") {
    g = $2 "-" $3 "-" $4; gsub("[/+]", "_", g); print $5 > (dir "/" g ".plan"); print $2, $3, $4, g }' \
    "$REPO/script/plans/figure1.tsv")
for panel in a b; do
    groups=($(echo "$cells" | awk -v p=$panel '$1 == p { print $4 }'))
    [ ${#groups[@]} -gt 0 ] || continue
    if [ $panel = a ] && [ "$SMT" = switch ]; then smt off; fi
    log "figure1 $d ($panel): ${#groups[@]} processes per repeat, $REPS repeats"
    for rep in $(seq 1 "$REPS"); do
        for g in $(rotate $((rep - 1)) "${groups[@]}"); do
            read -r _ sys cfg _ <<< "$(echo "$cells" | awk -v g="$g" '$4 == g')"
            o=$OUT/$d/$g-r$rep
            finished "$o" && continue
            if [ "$sys" = mars ] && [[ $cfg == ssd* ]]; then refresh "mars-$d-final"; fi
            measure "$o" "$d" "$sys" "$cfg" "$OUT/$d/plans/$g.plan"
        done
    done
    if [ $panel = a ] && [ "$SMT" = switch ]; then smt on; fi
done
if [[ " $SYSTEMS " == *" mars "* ]]; then
    if ! command -v fio > /dev/null && [ "${DRY_RUN:-0}" != 1 ]; then
        log "figure1: fio not installed, the drives' peak read rate is not measured"
    elif [ "${DRY_RUN:-0}" = 1 ] || [ ! -s "$OUT/$d/drives.json" ]; then
        refresh "mars-$d-final"
        drive_peak "$OUT/$d/drives"
    fi
fi
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/figure1.py" "$OUT"
