#!/bin/bash
# Run GEM over a plan of settings on one corpus's evaluation queries; writes the output to stdout.
#   baseline/gem/search.sh DATASET W<workers> PLAN        (DRY_RUN=1 prints the command instead)
# <workers> concurrent queries, one thread each, over one loaded index.
# PLAN: one setting per line, "NAME NPROBE EF RERANK_K" (graph clusters probed per query token, traversal beam,
# candidates rescored with exact float32 MaxSim).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
index_name() { case $1 in msmarco) echo k262144-c40960-r3-m24-efc80 ;; *) echo k262144-c10240-r6-m24-efc80 ;; esac; }
[ "${1:-}" = --index-name ] && { index_name "$2"; exit 0; }
d=${1:?usage: baseline/gem/search.sh DATASET W<workers> PLAN}; cfg=${2:?}; plan=${3:?}
[[ $cfg =~ ^W([0-9]+)$ ]] || die "config $cfg: W<workers>"
w=${BASH_REMATCH[1]}; R=$DATA/$d/raw; I=$DATA/$d/gem/$(index_name "$d"); Q=$(queries_of "$d")
launch "$ROOT/build/gem/gem_mvr" search "$R/emb.bin" "$R/doclens.bin" "$I" "$I/graph.bin" "$Q" --plan "$plan" --first 0 \
    --queries "${NQ:-$(nq_of "$Q")}" --passes 1 --workers "$w" --threads 1
