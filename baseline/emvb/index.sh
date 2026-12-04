#!/bin/bash
# EMVB's index for one corpus: the part every quantizer shares (PLAID's centroids, every token's centroid, every
# centroid's documents, the document lengths) and the residuals product-quantized with m = 128, the only variant the
# paper uses -> $DATA/<d>/emvb/{shared,pq128}.
#   baseline/emvb/index.sh DATASET [--download]
# Default, from scratch, CPU only (after setup.sh, whose environment has faiss-cpu 1.8.0, as the paper's build):
# py/emvb_build.py over the float16 token embeddings (widened exactly to float32) and PLAID's eight-bit index, which
# must exist first (baseline/plaid/index.sh DATASET, built or downloaded). EMVB's coarse partition is PLAID's: its
# centroids and every token's centroid (LoTTE 131,072 centroids, HotpotQA and MS MARCO 262,144). Only the product
# quantizer is trained: faiss ProductQuantizer(128 dimensions, m = 128, 8 bits) on the residuals of 262,144 tokens (64
# random ranges of 4,096 tokens, seed 0, 16 threads); then every token's residual is encoded. These are the paper's
# parameters; over PLAID's downloaded index, the inputs are the paper's too.
# Time: the paper's HotpotQA index took 27 min on a two-socket Xeon Silver 4214R (48 threads; training 135 s, encoding
# 1,412 s in 8 parts, embeddings read over the network); LoTTE and MS MARCO were built together with four other
# quantizers and not timed alone. On the paper's machine: not measured. Memory: not measured.
# Disk (shared + pq128): LoTTE 3.4 + 32 GiB, HotpotQA 3.9 + 34 GiB, MS MARCO 7.5 + 71 GiB.
# --download: the paper's index from the data store. The store keeps shared.tar as built and pq128.tar as a skeleton
# (pq128.skel.tar: the tar without its PQ codes, 99.6% of it; pq128.skel.json: where they go and the original tar's
# SHA-256). The codes are a deterministic function of the token embeddings, shared.tar and the trained codebook (in
# the skeleton): py/restore_emvb.py (numpy only) recomputes them with faiss's float32 rule and rebuilds pq128.tar,
# accepted only if its SHA-256 equals the original's. Measured with 32 workers: 6-13 min per corpus, about 1 GiB of
# memory per worker; it needs the full tar's disk space in $ROOT/tmp while it runs.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/emvb/index.sh DATASET [--download]}; download=${2:-}
I=$DATA/$d/emvb; R=$DATA/$d/raw; X=$DATA/$d/plaid/8bit; E=$ROOT/envs/emvb
fetch_raw "$d"  # --download too: the PQ codes are restored from the embeddings
if [ "$download" = --download ]; then
    T=$ROOT/tmp/emvb-$d
    if [ ! -e "$I/.shared.done" ] || [ ! -e "$I/.pq128.done" ]; then fetch "$STORE/$d/emvb/shared.tar" "$T/shared.tar"; fi
    if [ ! -e "$I/.pq128.done" ] && [ ! -s "$T/pq128.tar" ]; then
        for f in pq128.skel.tar pq128.skel.json; do fetch "$STORE/$d/emvb/$f" "$T/$f"; done
        py=python3; [ -x "$E/bin/python" ] && py=$E/bin/python
        log "emvb $d: restoring pq128.tar from its skeleton (see $T/restore.log)"
        "$py" -I "$HERE/py/restore_emvb.py" restore "$T/shared.tar" "$T/pq128.skel" "$R/emb.f16.bin" "$T/pq128.tar" \
            "$NCPU" > "$T/restore.log" 2>&1 || die "$d: EMVB pq128.tar restore (see $T/restore.log)"
        log "emvb $d: pq128.tar restored, SHA-256 equal to the paper's"
    fi
    for s in shared pq128; do
        [ -e "$I/.$s.done" ] && continue
        mkdir -p "$I" && tar -C "$I" -xf "$T/$s.tar" && touch "$I/.$s.done" || die "unpack emvb $d $s"
    done
    rm -rf "$T"
elif [ ! -e "$I/.shared.done" ] || [ ! -e "$I/.pq128.done" ]; then
    [ -s "$X/metadata.json" ] || die "EMVB's index reuses PLAID's eight-bit index: run baseline/plaid/index.sh $d first"
    [ -x "$E/bin/python" ] || die "EMVB's environment is missing: run baseline/emvb/setup.sh first"
    rm -rf "$I"; mkdir -p "$I"
    "$E/bin/python" -I "$HERE/py/emvb_build.py" "$R/emb.f16.bin" "$R/doclens.bin" "$X" "$I" --variants pq128 \
        --parts 8 --threads $((NCPU >= 8 ? NCPU / 8 : 1)) > "$I/emvb_build.out" 2>&1 ||
        die "$d: EMVB index (see $I/emvb_build.out)"
    touch "$I/.shared.done" "$I/.pq128.done"
fi
log "emvb $d: $I/shared and $I/pq128 ready"
