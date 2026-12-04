#!/bin/bash
# Run LEMUR over a plan of settings on one corpus's evaluation queries; writes the output to stdout.
#   baseline/lemur/search.sh DATASET CONFIG PLAN        (DRY_RUN=1 prints the command instead)
# One process (W: forked workers), the index resident in memory. CONFIG, as the paper's runs:
#   B<batch>-T<threads>  queries in batches of <batch>, <threads> threads
#   W<workers>           <workers> forked workers of one thread, one query each at a time, starting together (a start
#                        barrier); Figure 1a's mode (W48 with hyperthreading off)
#   F<threads>           every query in one batch on <threads> threads: LEMUR's fastest mode, Table 4's (F96)
# PLAN: one setting per line, "NAME K' EF" (candidates reranked with exact MaxSim, Glass search breadth).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/lemur/search.sh DATASET CONFIG PLAN}; cfg=${2:?}; plan=${3:?}
R=$DATA/$d/raw; P=$ROOT/envs/lemur-glass; Q=$(queries_of "$d"); nq=${NQ:-$(nq_of "$Q")}
if [[ $cfg =~ ^B([0-9]+)-T([0-9]+)$ ]]; then batch=${BASH_REMATCH[1]} threads=${BASH_REMATCH[2]} workers=1
elif [[ $cfg =~ ^W([0-9]+)$ ]]; then workers=${BASH_REMATCH[1]} threads=1 batch=1
elif [[ $cfg =~ ^F([0-9]+)$ ]]; then threads=${BASH_REMATCH[1]} workers=1 batch=$nq
else die "config $cfg: B<batch>-T<threads>, W<workers> or F<threads>"; fi
launch env PATH="$P/bin:$PATH" "$P/bin/python" "$HERE/py/lemur_mvr.py" search "$R/emb.bin" "$R/doclens.bin" \
    "$DATA/$d/lemur/cq-glass-r64-l800" "$Q" --plan "$plan" --ann glass-r64-l800 --first 0 \
    --queries "$nq" --passes 1 --k 100 --threads "$threads" --batch "$batch" --workers "$workers" --resident \
    --out-prefix "$ROOT/tmp/lemur-$d-$cfg"
