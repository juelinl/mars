#!/bin/bash
# One entry point for preparing systems and running the paper's experiments.
#   script/run.sh prepare [--mars-only | --system S,..] [--dataset D,..] [--download]
#                                                            build each system, fetch the corpora, and build each
#                                                            index from scratch (--download: the paper's indexes)
#   script/run.sh EXPERIMENT [options]                       run one experiment (script/sh/EXPERIMENT.sh),
#                                                            then its report (script/py/EXPERIMENT.py)
#   script/run.sh report EXPERIMENT                          the report only, from results already measured
# Options: --mars-only     MARS alone: no baseline is prepared or run, and the reports compare MARS with the paper's
#                          baseline numbers
#          --system S,..   systems (mars, lemur, emvb, gem, igp, plaid, warp; default: all the experiment uses)
#          --dataset D,..  corpora (lotte, hotpot, msmarco; default: all three)
#          --reps N        repeats (default: the experiment's, 3; Figure 4: 1)
#          --queries N     the first N evaluation queries only (a quick check: neither throughput nor recall is
#                          comparable with the full set's)
#          --dry-run       print every command instead of running it (works without the data or a build)
# Machine and data settings: script/config.sh (every value can be set in the environment).
set -euo pipefail
source "$(dirname "$0")/sh/common.sh"
what=${1:-}; [ -n "$what" ] || { sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 1; }; shift
[ "$what" = report ] && { exec python3 "$REPO/script/py/${1:?experiment}.py" "$ROOT/results/$1"; }
while [ $# -gt 0 ]; do
    case $1 in
        --mars-only) export SYSTEMS=mars; shift ;;
        --system) export SYSTEMS=${2//,/ }; shift 2 ;;
        --dataset) export DATASETS=${2//,/ }; shift 2 ;;
        --reps) export REPS=$2; shift 2 ;;
        --queries) export NQ=$2; shift 2 ;;
        --dry-run) export DRY_RUN=1; shift ;;
        --download) download=--download; shift ;;
        *) die "unknown option $1" ;;
    esac
done
if [ "${DRY_RUN:-0}" = 1 ]; then export OUT=${OUT:-${TMPDIR:-/tmp}}; OUT=${OUT%/}/mars-dry-run/$what; fi
[ -n "${NQ:-}" ] && [ -z "${OUT:-}" ] && export OUT=$ROOT/results/$what-q$NQ  # never mixed with full runs

if [ "$what" = prepare ]; then
    for s in ${SYSTEMS:-mars plaid emvb lemur igp gem warp}; do  # EMVB's index reuses PLAID's partition
        if [ "$s" = mars ]; then dir=$REPO/mars; else dir=$REPO/baseline/$s; fi
        log "prepare $s: setup"; bash "$dir/setup.sh"
        for d in $DATASETS; do log "prepare $s: index $d"; bash "$dir/index.sh" "$d" ${download:-}; done
    done
    exit 0
fi
[ "$what" != common ] && [ -f "$REPO/script/sh/$what.sh" ] || die "no experiment $what (script/sh/)"
exec bash "$REPO/script/sh/$what.sh"
