#!/bin/bash
# Run WARP over a plan of settings on one corpus's evaluation queries, in WARP's own setting (its XTR encoder's query
# embeddings and its index over the corpus's XTR embeddings); writes the output to stdout.
#   baseline/warp/search.sh DATASET W<workers>-T<threads> PLAN        (DRY_RUN=1 prints the command instead)
# On the CPU (CUDA hidden). <workers> processes of <threads> threads each, queries dealt round-robin, closed loop.
# With one thread (Table 5: W96-T1) the index is loaded once and the workers are forked from it, sharing it
# copy-on-write; with more, each worker loads its own (upstream's parallel scorer). Before every setting the workers
# wait at a start barrier until all have finished the previous one.
# PLAN: one setting per line, "NAME NPROBE T_PRIME BOUND" (T_PRIME 0: upstream's default), or NAME alone when it reads
# n<NPROBE>-t<T_PRIME>-b<BOUND>, e.g. n32-t100k-b256 (= n32-t100k-b256 32 100000 256).
# Reads: queries $DATA/<d>/xtr/queries.bin (HotpotQA: the BEIR test split), index $DATA/<d>/warp/xtr-4bit (index.sh).
# The output's ids are document ids of the corpus (XTR and ColBERTv2 number the documents alike): score recall with
# $DATA/<d>/xtr/gt.tsv (exact MaxSim over the XTR embeddings) and relevance with the corpus's labels (qrels_of).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/warp/search.sh DATASET W<workers>-T<threads> PLAN}; cfg=${2:?}; plan=${3:?}
[[ $cfg =~ ^W([0-9]+)-T([0-9]+)$ ]] || die "config $cfg: W<workers>-T<threads>"
workers=${BASH_REMATCH[1]} threads=${BASH_REMATCH[2]}
[ -z "${QSET:-}" ] || die "QSET=$QSET: WARP has no held-out XTR query sets (the evaluation queries only)"
P=$ROOT/envs/warp; Q=$DATA/$d/xtr/queries.bin
launch env PATH="$P/bin:$PATH" PYTHONPATH="$HERE/upstream" TORCH_EXTENSIONS_DIR="$ROOT/build/torch_ext_warp" \
    CUDA_VISIBLE_DEVICES= "$P/bin/python" "$HERE/py/warp_mvr.py" search "$DATA/$d/warp/xtr-4bit" "$Q" --plan "$plan" \
    --first 0 --queries "${NQ:-$(nq_of "$Q")}" --passes 1 --k 100 --workers "$workers" --threads "$threads" \
    --out-prefix "$ROOT/tmp/warp-$d-$cfg"
