#!/bin/bash
# Run IGP over a plan of settings on one corpus's evaluation queries; writes the output to stdout.
#   baseline/igp/search.sh DATASET <8bit|4bit>/T<threads> PLAN        (DRY_RUN=1 prints the command instead)
# One process, <threads> threads, centroid HNSW graph with M = 64 (built when the search starts), on IGP's eight-bit
# index or, with 4bit, its four-bit index (index.sh --bits 4; only Figure 4 uses it).
# PLAN: one setting per line, "NAME NPROBE K'" (centroids probed per query token, candidates refined).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
index_name() {  # DATASET [BITS]
    case $1 in lotte) c=261052 ;; hotpot) c=269212 ;; msmarco) c=390887 ;; esac
    echo "IGP-n_centroid_$c-n_bit_${2:-8}"
}
[ "${1:-}" = --index-name ] && { index_name "$2" "${3:-8}"; exit 0; }
d=${1:?usage: baseline/igp/search.sh DATASET <8bit|4bit>/T<threads> PLAN}; cfg=${2:?}; plan=${3:?}
[[ $cfg =~ ^([48])bit/T([0-9]+)$ ]] || die "config $cfg: <8bit|4bit>/T<threads>"
bits=${BASH_REMATCH[1]} t=${BASH_REMATCH[2]}; P=$ROOT/envs/igp; Q=$(queries_of "$d")
launch env IGP_PROBE_M=64 "$P/bin/python" "$HERE/py/igp_mvr.py" search "$DATA/$d/igp/$(index_name "$d" "$bits")" \
    "$DATA/$d/raw/doclens.bin" "$Q" --plan "$plan" --first 0 --queries "${NQ:-$(nq_of "$Q")}" --passes 1 \
    --threads "$t" --module-dir "$ROOT/build/igp"
