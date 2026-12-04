#!/bin/bash
# Run EMVB over a plan of settings on one corpus's evaluation queries; writes the output to stdout.
#   baseline/emvb/search.sh DATASET W<workers> PLAN        (DRY_RUN=1 prints the command instead)
# EMVB's own execution (one query at a time per single-threaded scorer) in <workers> processes forked from one loaded
# index, pinned to CPUs 0 .. <workers>-1 (48: one per core; 96: both hyperthreads). Two warm-up queries per worker.
# PLAN: one setting per line, "NAME NPROBE THRESH N_DOC_TO_SCORE OUT_SECOND_STAGE THRESH_QUERY".
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/emvb/search.sh DATASET W<workers> PLAN}; cfg=${2:?}; plan=${3:?}
[[ $cfg =~ ^W([0-9]+)$ ]] || die "config $cfg: W<workers>"
w=${BASH_REMATCH[1]}; Q=$(queries_of "$d")
launch env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 "$ROOT/build/emvb/mvr_emvb" --index "$DATA/$d/emvb/pq128" \
    --queries "$Q" --plan "$plan" --first 0 --nq "${NQ:-$(nq_of "$Q")}" --passes 1 --warmup 2 --workers "$w" \
    --cpus "0-$((w - 1))"
