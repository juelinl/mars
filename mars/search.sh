#!/bin/bash
# Run MARS over a plan of settings on one corpus's evaluation queries; writes mars_search's output to stdout.
#   mars/search.sh DATASET CONFIG PLAN        (DRY_RUN=1 prints the command instead)
# CONFIG is a placement, optionally followed by options joined with '+' (e.g. dram+full8+nofill+profile).
# Placements (tiers: router + IVF one-bit codes, flat one-bit records, residuals), each with progressive reranking from
# the residuals' high and low planes (the planes index), MARS's default:
#   dram    every tier in DRAM; 96 query lanes of one thread
#   hybrid  residuals on SSD; 96 lanes of one thread
#   ssd     every tier on SSD; one lane of one thread per physical core of $CPUS (48 x 1 on the paper's machine, the
#           siblings idle; the paper's all-SSD runs)
# Options:
#   full8    full eight-bit reranking instead of progressive reranking: the final index, whose residuals are whole
#            eight-bit records (--progressive off)
#   profile  per-query stage times and reads in every output row (--profile)
#   nofill   no missing-token fill (--fill-missing off), so that the merge's other reductions, which cannot fill,
#            return the same results
#   rabitq   with full8: refinement and reranking with RaBitQ-Library v0.7.0's AVX-512 kernels instead of MARS's, on
#            the index variant whose flat records use the library's FastScan layout (mars/index.sh DATASET --variant
#            fastscan; with docorder, --variant docorder-fastscan). The library's kernel reranks at eight bits only
#   vnni     refinement and reranking with the AVX-512 VNNI kernels instead of AMX (the same scores; Figure 5)
#   merge    the merge by WARP's sorted-list merge of each query token's matches (--reduce merge) instead of the
#            partitioned document-score reduction
#   dense    the merge in dense arrays indexed by document ID, as Chimera's (--reduce dense)
#   docorder with full8: the index variant without similarity placement: documents and IVF leaves in document-ID order
#            (mars/index.sh DATASET --variant docorder). full8+rabitq+docorder+dense is Chimera-CPU, the paper's CPU
#            baseline: RaBitQ-Library's kernels, dense arrays, document-ID order
#   nopagemates  no page-mates (--page-mates off): candidates' page-mates are not refined (only matters with the flat
#            tier on SSD)
#   single<T>  one query at a time on T threads, each on its own physical core (the first T cores of $CPUS: a core's
#            first hardware thread; Figure 8's core sweep)
#   percore  one lane of one thread per physical core of $CPUS (a core's first hardware thread; on the paper's machine
#            48 x 1 on CPUs 0-47, their hyperthread siblings idle): the paper's all-SSD runs, and the all-DRAM
#            runs with hyperthreading off, which the experiment switches off (Table 4's all-DRAM Chimera-CPU row, Figure 1a)
#   dumpshortlist  with dram, for Figure 7: the final index, one query at a time, no warm-up; every refined candidate
#            reranked at eight bits (the plan row's fixed shortlist = K_doc), and each candidate's one-bit and eight-bit
#            scores and shared-winner V written to $DUMP (--dump-shortlist)
#   dumpintervals  with dram, for Figure 7: the final index, one query at a time, no warm-up; progressive reranking
#            emulated from the eight-bit residuals, and every shortlisted document's per-token high-plane winners,
#            factors and scores written to $DUMP (--dump-intervals)
#   onelane  one lane of one thread on the first physical core of $CPUS (Section 7.3's one-lane counters)
#   open<R>  the open loop (Section 7.8, Figure 8): Poisson arrivals at R queries/s in the lanes, one schedule over a warm-up of
#            ARRIVAL_WARMUP_S (20) + a window of ARRIVAL_WINDOW_S (60) seconds, cycling through the queries, then at most
#            DRAIN_TIMEOUT_S (60) seconds of drain; latency counts from each query's arrival
#   seed<N>  with open<R>: the arrival schedule's seed (1)
#   drives<N>  the index striped over the first N drives only (mars/index.sh DATASET --drives N; Figures 6 and 8)
# Merge-study options (Section 7.3):
#   pmu1, pmu2  hardware counters per merge and scan, summed over every lane ([PMU] line per pass; --pmu-events; needs
#            perf_event access, kernel.perf_event_paranoid <= 2): set 1 = L2 misses (l2_rqsts.miss), last-level cache
#            misses (longest_lat_cache.miss), L1D read misses; set 2 = dTLB walks, loads missing L2, loads missing L3
#            (mem_load_retired.l2_miss / l3_miss); event encodings from perf list on this CPU (else Golden Cove's, the
#            paper's)
#   twopass  the partitioned reduction in two passes (maxima, then sums) instead of one (--reduce-passes 2)
#   denseid, denseperm  with dense: document IDs through an identity table, or through a random permutation (seed 1)
#            (--dense-ids identity|permuted)
# PLAN: one setting per line, "NAME N_PROBE K_DOC C_SHORTLIST [C_LOW]" (e.g. n32-k1800-c955 32 1800 0.955); an integer in
# place of C_SHORTLIST reranks that fixed number of documents (e.g. n48-k1800-s424 48 1800 424).
# Every query, k = 100, 500 warm-up queries, bound to $CPUS and memory node $MEMNODE. NQ: fewer queries; QUERIES:
# another query file (format of raw/queries.bin) in place of the corpus's evaluation queries.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../script/sh/common.sh"
d=${1:?usage: mars/search.sh DATASET PLACEMENT[+OPTION...] PLAN}; config=${2:?}; plan=${3:?}
M=$DATA/$d/mars; Q=${QUERIES:-$(queries_of "$d")}
IFS=+ read -r -a parts <<< "$config"
case ${parts[0]} in
    dram) tiers=ram,ram,ram lanes=$NCPU ;;
    hybrid) tiers=ram,ram,ssd lanes=$NCPU ;;
    ssd) tiers=ssd,ssd,ssd lanes=$((NCPU / 2)) per_core=1 ;;
    *) die "placement ${parts[0]}: dram, hybrid or ssd" ;;
esac
index=$M/planes rerank=(--progressive on --top-m 10) extra=()  # progressive reranking from the planes
pagemates=on warmup=500 cpus=$CPUS threads=$NCPU per_core=${per_core:-}
# physical_cores N: the first N CPUs of $CPUS that are their core's first hardware thread (N = all: every one). Without
# sysfs, as on a laptop's dry run: the first N CPUs of $CPUS; with hyperthreading off, offline siblings are skipped.
physical_cores() {
    local want=$1 part c f first list=()
    for part in ${CPUS//,/ }; do
        for c in $(seq "${part%-*}" "${part#*-}"); do
            f=/sys/devices/system/cpu/cpu$c/topology/thread_siblings_list
            if [ -r "$f" ]; then first=$(cut -d, -f1 < "$f"); [ "${first%-*}" = "$c" ] || continue
            elif [ -d "/sys/devices/system/cpu/cpu$c" ]; then continue; fi  # offline: hyperthreading off
            list+=("$c"); [ "$want" = all ] || [ ${#list[@]} -lt "$want" ] || { (IFS=,; echo "${list[*]}"); return; }
        done
    done
    if [ "$want" = all ] && [ ${#list[@]} -gt 0 ]; then
        # without sysfs (a dry run): the paper machine's layout, siblings at +NCPU/2 (script/config.sh)
        [ -r /sys/devices/system/cpu/cpu0/topology/thread_siblings_list ] || list=("${list[@]:0:$((NCPU / 2))}")
        (IFS=,; echo "${list[*]}"); return
    fi
    die "CPUS ($CPUS) has fewer than $want physical cores"
}
fs= id= ndr=  # index variant: FastScan flat records (rabitq), document-ID order (docorder), drives (drives<N>)
bin=$ROOT/build/mars/mars_search
# pmu_event NAME FALLBACK: the event's raw config (umask << 8 | event) from perf list, else FALLBACK (Golden Cove)
pmu_event() {
    local x e u
    x=$(perf list --details "$1" 2>/dev/null | grep -m1 -o 'event=0x[0-9a-fA-F]*.*umask=0x[0-9a-fA-F]*' || true)
    e=$(echo "$x" | grep -o 'event=0x[0-9a-fA-F]*' | cut -d= -f2 || true)
    u=$(echo "$x" | grep -o 'umask=0x[0-9a-fA-F]*' | cut -d= -f2 || true)
    if [ -n "$e" ] && [ -n "$u" ]; then printf '0x%x\n' $(((u << 8) | e)); else echo "$2"; fi
}
for option in "${parts[@]:1}"; do
    case $option in
        full8) index=$M/final rerank=(--progressive off) ;;
        profile) extra+=(--profile) ;;
        nofill) extra+=(--fill-missing off) ;;
        rabitq) fs=fastscan; extra+=(--refine-kernel rabitq-lut --rerank-kernel rabitq) ;;
        vnni) extra+=(--refine-kernel vnni --rerank-kernel vnni) ;;
        merge) extra+=(--reduce merge) ;;
        dense) extra+=(--reduce dense) ;;
        docorder) id=docorder ;;
        nopagemates) pagemates=off ;;
        single[0-9]*) per_core=; threads=${option#single} lanes=1; cpus=$(physical_cores "$threads") ;;
        percore) per_core=; cpus=$(physical_cores all); threads=$(echo "$cpus" | tr , '\n' | wc -l | tr -d ' '); lanes=$threads ;;
        dumpshortlist)
            per_core= lanes=1 warmup=0 index=$M/final rerank=(--progressive off)
            extra+=(--dump-shortlist "${DUMP:?DUMP=FILE}") ;;
        open[0-9]*) extra+=(--arrival-qps "${option#open}" --arrival-window-s "${ARRIVAL_WINDOW_S:-60}"
                            --arrival-warmup-s "${ARRIVAL_WARMUP_S:-20}" --drain-timeout-s "${DRAIN_TIMEOUT_S:-60}") ;;
        seed[0-9]*) extra+=(--arrival-seed "${option#seed}") ;;
        drives[0-9]*) ndr=${option#drives} ;;
        onelane) per_core=; lanes=1 threads=1; cpus=$(physical_cores 1) ;;
        pmu1) extra+=(--pmu-events "$(pmu_event l2_rqsts.miss 0x3f24),$(pmu_event longest_lat_cache.miss 0x412e),l1d") ;;
        pmu2) extra+=(--pmu-events "$(pmu_event dtlb_load_misses.walk_completed 0xe12),$(pmu_event mem_load_retired.l2_miss 0x10d1),$(pmu_event mem_load_retired.l3_miss 0x20d1)") ;;
        twopass) extra+=(--reduce-passes 2) ;;
        denseid) extra+=(--dense-ids identity) ;;
        denseperm) extra+=(--dense-ids permuted) ;;
        dumpintervals)
            per_core= lanes=1 warmup=0 index=$M/final
            rerank=(--progressive on --top-m 10 --progressive-split 4 --progressive-audit)
            extra+=(--dump-intervals "${DUMP:?DUMP=FILE}") ;;
        *) die "option $option: see mars/search.sh's header" ;;
    esac
done
if [ -n "$per_core" ]; then  # the SSD placements' default: one lane of one thread per physical core
    cpus=$(physical_cores all); threads=$(echo "$cpus" | tr , '\n' | wc -l | tr -d ' '); lanes=$threads
fi
if [ -n "$ndr" ]; then
    [ -z "$fs$id" ] || die "drives<N>: not with rabitq or docorder"
    index=$index-d$ndr
fi
if [ -n "$fs$id" ]; then  # fastscan, docorder, docorder-fastscan: variants of the final (eight-bit) index
    [ "${rerank[*]}" = "--progressive off" ] && [ "$index" = "$M/final" ] || die "rabitq, docorder: with full8"
    index=$M/$id${id:+${fs:+-}}$fs
fi
launch numactl --physcpubind="$cpus" --membind="$MEMNODE" "$bin" "$index" "$Q" \
    --kernels "$KERNELS" --device "$DEVICE" --tiers $tiers --io sync --threads "$threads" --lanes $lanes \
    --page-mates $pagemates --plan "$plan" --first 0 --queries "${NQ:-$(nq_of "$Q")}" --k 100 --warmup $warmup \
    "${rerank[@]}" ${extra[@]+"${extra[@]}"}
