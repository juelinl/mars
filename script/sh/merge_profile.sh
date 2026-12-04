#!/bin/bash
# Section 7.3: why the partitioned reduction is faster than dense arrays (hardware counters per merge). Figure 5's
# conditions: every tier in DRAM, hyperthreading off, one lane of one thread per physical core, AMX kernels, --profile,
# no fill, full eight-bit reranking, Figure 1a's Recall@100 0.95 setting per corpus (plans/merge_profile.tsv). Six
# reductions: merge (sorted-list merge), dense (dense arrays), part (MARS's partitioned reduction, one pass), part2
# (partitioned, two passes), dense-id / dense-perm (dense arrays with document IDs through an identity table / a random
# permutation; mars_search --reduce-passes 2, --dense-ids identity|permuted). Per corpus:
#   timing    three rotated repeats of the six, no counters: <d>-<arm>-t<rep>
#   counters  each arm once with counter set 1 (L2, last-level cache and L1D read misses) and once with set 2 (dTLB
#             walks, loads missing L2 and L3; mars_search --pmu-events): <d>-<arm>-p<set>
#   one lane  merge, dense and part on one core over the first 1,000 queries, sets 1 and 2: <d>-<arm>-one-p<set>
# Hyperthreading is switched off for the experiment and back on after it (SMT=keep leaves it). The counters need
# perf_event access (kernel.perf_event_paranoid <= 2, or root, as MARS runs) and perf to resolve their encodings.
# py/merge_profile.py prints the section's numbers beside the paper's. About 1.5-2 hours on the paper's machine.
#   script/run.sh merge_profile [--dataset ...] [--reps N] [--dry-run]
set -euo pipefail
source "$(dirname "$0")/common.sh"
OUT=${OUT:-$ROOT/results/merge_profile}; REPS=${REPS:-3}; SYSTEMS=${SYSTEMS:-mars}
[[ " $SYSTEMS " == *" mars "* ]] || exit 0
ARMS="merge dense part part2 dense-id dense-perm"; ONE="merge dense part"
base=dram+full8+nofill+profile+percore
arm_cfg() {  # ARM -> search.sh config
    case $1 in
        merge) echo "$base+merge" ;;
        dense) echo "$base+dense" ;;
        part) echo "$base" ;;
        part2) echo "$base+twopass" ;;
        dense-id) echo "$base+dense+denseid" ;;
        dense-perm) echo "$base+dense+denseperm" ;;
    esac
}
mkdir -p "$OUT/plans"
if [ "$SMT" = switch ]; then smt off; fi
for d in $DATASETS; do
    awk -F'\t' -v d="$d" '!/^#/ && $1 == d { print $2 }' "$REPO/script/plans/merge_profile.tsv" > "$OUT/plans/$d.plan"
    [ -s "$OUT/plans/$d.plan" ] || continue
    log "merge_profile $d: $(($(echo $ARMS | wc -w) * (REPS + 2) + 2 * $(echo $ONE | wc -w))) processes"
    for rep in $(seq 1 "$REPS"); do
        for arm in $(rotate $((rep - 1)) $ARMS); do
            measure "$OUT/$d-$arm-t$rep" "$d" mars "$(arm_cfg $arm)" "$OUT/plans/$d.plan"
        done
    done
    for s in 1 2; do
        for arm in $ARMS; do measure "$OUT/$d-$arm-p$s" "$d" mars "$(arm_cfg $arm)+pmu$s" "$OUT/plans/$d.plan"; done
    done
    for s in 1 2; do
        for arm in $ONE; do
            NQ=${NQ:-1000} measure "$OUT/$d-$arm-one-p$s" "$d" mars "$(arm_cfg $arm)+pmu$s+onelane" "$OUT/plans/$d.plan"
        done
    done
done
if [ "$SMT" = switch ]; then smt on; fi
[ "${DRY_RUN:-0}" = 1 ] || python3 "$REPO/script/py/merge_profile.py" "$OUT"
