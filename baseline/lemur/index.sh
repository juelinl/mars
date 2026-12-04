#!/bin/bash
# LEMUR's index for one corpus in the paper's setting cq-glass-r64-l800: the trained MLP, one proxy vector per document
# and a Glass HNSW graph over the proxies -> $DATA/<d>/lemur/cq-glass-r64-l800 (what search.sh reads); plus the
# float32 token embeddings LEMUR trains on and reranks with ($DATA/<d>/raw/emb.bin).
#   baseline/lemur/index.sh DATASET [--download]
# Default, from scratch (after setup.sh; training on one NVIDIA GPU, everything else on the CPU):
#   1. the training set, a dataset input fetched from the store: train-corpus-query.bin, 4,000 corpus passages encoded
#      with the ColBERTv2 query encoder (128,000 tokens; REPRODUCE.md says how it was made);
#   2. py/lemur_mvr.py train: upstream fit()'s defaults, which are the LEMUR paper's (one hidden layer 128 -> 2048,
#      8,192 sampled output documents, 100,000 training tokens, 100 epochs, Adam 3e-3, batch 512, gradient clip 0.5;
#      seed 0), then each document's proxy by least squares over 16,384 tokens -> mlp.pt, W.npy (2,048 float32 each);
#   3. py/lemur_mvr.py ann: Glass HNSW over the proxies, R = 64, L = 800, built on SQ8U codes -> glass-r64-l800.glass.
# Measured for the paper's indexes (LoTTE / HotpotQA / MS MARCO):
#   training  one NVIDIA A16 GPU (15 GiB; peak 9.4-9.6 GiB allocated): 27 / 33 / 62 min; host max RSS 148 / 178 /
#             233 GiB, which counts the pages of the memory-mapped float32 corpus
#   Glass     32 threads of an AMD EPYC 9654: 17 / 36 / 63 min, peak memory 24 / 54 / 88 GiB
#   output    W.npy 19.9 / 42.9 / 72.4 GB, graph 0.64 / 1.38 / 2.34 GB
# Other GPUs and CPUs, and the paper's search machine: not measured. CUDA training is not bit-reproducible, so a rebuilt
# index differs from the paper's file by file (compare recall, not checksums). LEMUR_DEVICE=cpu trains on the CPU
# instead (not measured; upstream trains with mixed precision on the GPU only).
# --download: the paper's index files from the store instead (with MANIFEST.txt: their sizes and SHA-256).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/lemur/index.sh DATASET [--download]}; download=${2:-}
case $download in "" | --download) ;; *) die "usage: baseline/lemur/index.sh DATASET [--download]" ;; esac
R=$DATA/$d/raw; L=$DATA/$d/lemur; O=$L/cq-glass-r64-l800; P=$ROOT/envs/lemur-glass
fetch_raw "$d" fp32

if [ "$download" = --download ]; then
    fetch "$STORE/$d/lemur/cq-glass-r64-l800/" "$O"
elif [ ! -e "$O" ]; then
    [ -x "$P/bin/python" ] || die "no $P: run baseline/lemur/setup.sh first"
    lemur() { env PATH="$P/bin:$PATH" "$P/bin/python" "$HERE/py/lemur_mvr.py" "$@"; }
    dev=${LEMUR_DEVICE:-cuda}; B=$O.build  # built in B, renamed to O when complete
    # the training set (stored with the paper's index; the .json next to it describes it in meta.json)
    for f in train-corpus-query.bin train-corpus-query.bin.ids train-corpus-query.bin.json; do
        fetch "$STORE/$d/lemur/cq-glass-r64-l800/$f" "$L/$f"
    done
    mkdir -p "$B"
    if [ ! -s "$B/meta.json" ]; then  # meta.json is written last
        if [ "$dev" = cuda ]; then
            env PATH="$P/bin:$PATH" "$P/bin/python" -c "import sys, torch; sys.exit(not torch.cuda.is_available())" ||
                die "$d: no CUDA GPU for training (train on a machine with one NVIDIA GPU, or use --download)"
        fi
        rm -f "$B/mlp.pt" "$B/W.npy"; t=$SECONDS
        lemur train "$R/emb.bin" "$R/doclens.bin" "$B" --device "$dev" --threads "$NCPU" \
            --learn-queries "$L/train-corpus-query.bin" --learn-first 0 > "$L/train.log" 2>&1 ||
            die "$d: training (see $L/train.log)"
        log "lemur $d: model and proxies in $(((SECONDS - t) / 60)) min"
    fi
    if [ ! -s "$B/glass-r64-l800.json" ]; then  # written after the graph
        t=$SECONDS
        lemur ann "$B" --kind glass --R 64 --L 800 --quant SQ8U --threads "$NCPU" --out glass-r64-l800 \
            > "$L/glass.log" 2>&1 || die "$d: Glass graph (see $L/glass.log)"
        log "lemur $d: Glass graph in $(((SECONDS - t) / 60)) min"
    fi
    mv "$B" "$O"
fi
log "lemur $d: $O ready"
