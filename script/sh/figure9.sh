#!/bin/bash
# Figure 9 and Section 7.9: the larger corpora (Wikipedia, MS MARCO v2) at Recall@100 >= 0.95. Bars: MARS hybrid and
# all-SSD, Chimera-CPU all-SSD, and PLAID (its whole index in DRAM on Wikipedia; memory-mapped from the SSDs on MS MARCO
# v2, whose index exceeds DRAM), each at the configuration and setting in plans/figure9.tsv.
# The corpora's raw/ files come from the data store, 2.5 TB of embeddings (dataset/README.md, "The larger corpora").
# Then the indexes (MARS's partition for these corpora is in mars/build.json; Chimera-CPU's index variant is built
# here when missing; PLAID: the eight-bit index only, and on MS MARCO v2 its single-chunk copy):
#   script/run.sh prepare --mars-only --dataset wiki,msmarco2
#   PLAID_BITS=8 script/run.sh prepare --system plaid --dataset wiki
#   PLAID_BITS=8 PLAID_COALESCE=1 script/run.sh prepare --system plaid --dataset msmarco2
# Protocol (as the paper's runs):
#   MARS, Chimera-CPU  per corpus, REPS repeats; a repeat runs each bar once, as its own process over all evaluation
#            queries, the bars in an order rotated by one per repeat; the files of the index a process reads are
#            rewritten right before it. Memory: the largest peak PSS over the repeats (the setting alone in its process).
#   PLAID    REPS processes without the memory sampler (it walks every page of every forked worker: ~6% slower), then
#            one process under it for the peak memory. Wikipedia: the page cache is dropped before each process.
#            MS MARCO v2: warm, as a deployed memory-mapped index runs: one discarded warm-up process over the first
#            WARM_NQ (1,000) queries, then the repeats and the memory run without dropping the page cache. The paper
#            ran it on its own instance with the six drives in one md RAID 0 (whole disks, 512 KiB chunks, ext4) holding
#            the index (DATA there; MARS's per-drive file systems cannot share the drives), with 16 KiB readahead on
#            that device (blockdev --setra 32; at the default 6 MiB each page fault read ~4 MB): set here unless
#            PLAID_RA=0. So on the paper's machine MS MARCO v2's PLAID bar is a run of its own: --system plaid.
#   py/figure9.py: per bar the median throughput (PLAID: the best repeat, as the paper) and the largest peak memory.
#   script/run.sh figure9 [--dataset wiki,msmarco2] [--system mars,plaid] [--reps N] [--queries N] [--dry-run]
# (--system mars: MARS's and Chimera-CPU's bars; --dataset: wiki and msmarco2 only, both by default.)
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/figure9}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-"mars plaid"}
PLANS=$REPO/script/plans/figure9.tsv
large=""; for d in $DATASETS; do case $d in wiki | msmarco2) large="$large $d" ;; esac; done
[ -n "$large" ] || large="wiki msmarco2"  # the default corpora (lotte hotpot msmarco) are not Figure 9's
has() { [[ " $SYSTEMS " == *" $1 "* ]]; }

# variant CONFIG: the MARS index variant a configuration reads (Chimera-CPU: fastscan or docorder-fastscan), else empty
variant() {
    local v=""
    [[ $1 == *docorder* ]] && v=docorder
    [[ $1 == *rabitq* ]] && v=${v:+$v-}fastscan
    echo "$v"
}
# row DATASET SYSTEM PLACEMENT FIELD: one field of the plan's bar (config, plan_row)
row() {
    awk -F'\t' -v d="$1" -v s="$2" -v p="$3" -v f="$4" '
        NR > 1 && !/^#/ && $1 == d && $2 == s && $3 == p { print (f == "config" ? $4 : $5) }' "$PLANS"
}

for d in $large; do
    mkdir -p "$OUT/$d/plans"
    # --- MARS and Chimera-CPU
    bars=()
    if has mars; then
        bars=($(awk -F'\t' -v d="$d" 'NR > 1 && !/^#/ && $1 == d && ($2 == "mars" || $2 == "chimera") { print $2 "-" $3 }' "$PLANS"))
    fi
    if [ ${#bars[@]} -gt 0 ]; then
        for b in "${bars[@]}"; do
            row "$d" "${b%%-*}" "${b#*-}" plan_row > "$OUT/$d/plans/$b.plan"
            v=$(variant "$(row "$d" "${b%%-*}" "${b#*-}" config)")
            if [ -n "$v" ] && [ ! -s "$DATA/$d/mars/$v/manifest.json" ]; then
                if [ "${DRY_RUN:-0}" = 1 ]; then echo "# mars/index.sh $d --variant $v"
                else bash "$REPO/mars/index.sh" "$d" --variant "$v"; fi
            fi
        done
        log "figure9 $d: ${#bars[@]} MARS processes per repeat, $REPS repeats"
        for rep in $(seq 1 "$REPS"); do
            for b in $(rotate $((rep - 1)) "${bars[@]}"); do
                o=$OUT/$d/$b-r$rep
                finished "$o" && continue
                cfg=$(row "$d" "${b%%-*}" "${b#*-}" config); v=$(variant "$cfg")
                if [ -n "$v" ]; then refresh "mars-$d-$v"
                elif [[ $cfg != dram* ]]; then refresh "mars-$d-final" "mars-$d-planes"; fi
                measure "$o" "$d" mars "$cfg" "$OUT/$d/plans/$b.plan"
            done
        done
    fi
    # --- PLAID
    if has plaid; then
        place=$(awk -F'\t' -v d="$d" 'NR > 1 && !/^#/ && $1 == d && $2 == "plaid" { print $3 }' "$PLANS")
        [ -n "$place" ] || continue
        b=plaid-$place cfg=$(row "$d" plaid "$place" config)
        row "$d" plaid "$place" plan_row > "$OUT/$d/plans/$b.plan"
        log "figure9 $d: PLAID ($cfg), $REPS repeats and a memory run"
        keep=0
        if [[ $cfg == *mmap* ]]; then
            if [ "${PLAID_RA:-1}" = 1 ] && [ "${DRY_RUN:-0}" != 1 ]; then
                dev=$(df -P "$DATA/$d/plaid" | awk 'NR == 2 {print $1}')
                $SUDO blockdev --setra 32 "$dev" || log "readahead of $dev not set (needs root)"
                note=""; [[ $dev == /dev/md* ]] || note=" (not an md RAID 0, unlike the paper's)"
                log "PLAID index on $dev: readahead $(blockdev --getra "$dev" 2>/dev/null || echo unknown) sectors$note"
            fi
            # warm-up (discarded): the page cache dropped once, then kept for the measured processes
            finished "$OUT/$d/$b-r1" || MEMRUN=0 NQ=${WARM_NQ:-1000} measure "$OUT/$d/$b-warm" "$d" plaid "$cfg" "$OUT/$d/plans/$b.plan"
            keep=1
        fi
        for rep in $(seq 1 "$REPS"); do
            MEMRUN=0 KEEP_CACHE=$keep measure "$OUT/$d/$b-r$rep" "$d" plaid "$cfg" "$OUT/$d/plans/$b.plan"
        done
        KEEP_CACHE=$keep measure "$OUT/$d/$b-mem" "$d" plaid "$cfg" "$OUT/$d/plans/$b.plan"
    fi
done
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/figure9.py" "$OUT"
