#!/bin/bash
# Run PLAID over a plan of settings on one corpus's evaluation queries; writes the output to stdout.
#   baseline/plaid/search.sh DATASET <4bit|8bit>/T<threads>-W<workers>[+share][+mmap] PLAN   (DRY_RUN=1 prints the command)
# The index is loaded once and <workers> processes are forked from it (one copy-on-write copy), <threads> torch
# threads each (share, the default, may be written out). mmap: the single-chunk copy <bits>-coalesced (index.sh with
# PLAID_COALESCE=1) memory-mapped (upstream's load_index_with_mmap), for an index larger than DRAM (MS MARCO v2,
# Figure 9; the paper's: on an md RAID 0 over the six whole drives with 16 KiB readahead, script/sh/figure9.sh).
# PLAN: one setting per line, "NAME NCELLS CENTROID_SCORE_THRESHOLD NDOCS".
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/plaid/search.sh DATASET <4bit|8bit>/T<threads>-W<workers> PLAN}; cfg=${2:?}; plan=${3:?}
[[ $cfg =~ ^([48]bit)/T([0-9]+)-W([0-9]+)((\+(share|mmap))*)$ ]] || die "config $cfg: <4bit|8bit>/T<threads>-W<workers>[+share][+mmap]"
bits=${BASH_REMATCH[1]} threads=${BASH_REMATCH[2]} workers=${BASH_REMATCH[3]} index=$bits mmap=()
[[ ${BASH_REMATCH[4]} == *+mmap* ]] && index=$bits-coalesced mmap=(--mmap)
P=$ROOT/envs/plaid; Q=$(queries_of "$d")
launch env PATH="$P/bin:$PATH" PYTHONPATH="$HERE/upstream" TORCH_EXTENSIONS_DIR="$ROOT/build/torch_ext" \
    "$P/bin/python" "$HERE/py/plaid_mvr.py" search "$DATA/$d/plaid/$index" "$Q" --plan "$plan" --first 0 \
    --queries "${NQ:-$(nq_of "$Q")}" --passes 1 --workers "$workers" --threads "$threads" --share \
    ${mmap[@]+"${mmap[@]}"} --out-prefix "$ROOT/tmp/plaid-$d-$bits"
