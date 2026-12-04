#!/bin/bash
# PLAID's two indexes for one corpus, with four-bit and eight-bit residuals -> $DATA/<d>/plaid/{4bit,8bit}.
# EMVB's index is built from the eight-bit one (baseline/emvb/index.sh).
#   baseline/plaid/index.sh DATASET [--download]
# PLAID_BITS: the indexes to build (default "4 8"; the larger corpora of Figure 9: 8). PLAID_COALESCE=1: also the
# index's single-chunk copy <bits>-coalesced (upstream's colbert.utils.coalesce), which search.sh's mmap option reads
# (MS MARCO v2, Figure 9). The embeddings: raw/emb.f16.bin, else raw/emb.npy (the larger corpora, dataset/README.md).
# Default, from scratch, CPU only (after setup.sh): upstream's indexer through py/plaid_mvr.py index over the float16
# token embeddings (every value widens exactly to the float32 original), with the parameters of the paper's indexes:
# ColBERTConfig defaults except nbits (4, 8); 2^floor(log2(16 sqrt(N))) centroids for N tokens (LoTTE 131,072, HotpotQA
# and MS MARCO 262,144); faiss k-means, 4 iterations, seed 123, on the tokens of 1 + int(16 sqrt(120 M)) random
# documents (M documents) less a 5% (at most 50,000 tokens) held-out set, from which the residual buckets come;
# 25,000 documents per chunk. Each index runs its own k-means, as the paper's two did. The paper's indexes ran
# k-means (faiss 1.7.2) and the token assignment on a GPU, in float16, over an unseeded sample; here faiss-cpu 1.7.4,
# float32, and upstream's seeded sample (12345): an equivalent index, not the same centroids. Being seeded, the two
# indexes came out with the same centroids and token assignment on a LoTTE subset (the paper's two differ).
# Time and memory: the paper's indexes were built on one V100 GPU with 32 CPU cores, 16-27 min per index for LoTTE
# and HotpotQA and 50-52 min for MS MARCO, peak RSS 119-153 GiB. This CPU build at full scale: not measured.
# Disk (4-bit + 8-bit): LoTTE 18 + 34 GiB, HotpotQA 19 + 36 GiB, MS MARCO 40 + 75 GiB.
# On a GPU instead (much faster; how the paper's indexes were built): PLAID_ENV=<a conda environment with CUDA torch
# and faiss-gpu, e.g. from upstream/conda_env.yml> CUDA_VISIBLE_DEVICES=0 baseline/plaid/index.sh DATASET. Upstream
# then runs k-means and the token assignment on the GPU (torch sees a device). Not timed in this repository.
# --download: the paper's indexes from the data store. The store keeps each index without its <i>.residuals.pt files
# (95% of it): they are a deterministic function of the token embeddings, the centroids, the bucket cutoffs and the
# stored codes, and py/restore_residuals.py (PLAID's environment) recomputes them on the CPU, byte for byte; each file
# is then checked against the original's SHA-256 (<bits>bit.residuals.sha256 in the store). Measured with 32 workers:
# 2.5-6 min per index of the three main corpora; Wikipedia about 1 h, MS MARCO v2 about 2.5 h. About 10 GiB of
# memory per worker (PLAID_RESTORE_WORKERS, default: NCPU, at most one per 10 GiB available).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/plaid/index.sh DATASET [--download]}; download=${2:-}
I=$DATA/$d/plaid; R=$DATA/$d/raw; P=${PLAID_ENV:-$ROOT/envs/plaid}
X=$ROOT/build/torch_ext; [ -n "${PLAID_ENV:-}" ] && X=$ROOT/build/torch_ext-$(basename "$PLAID_ENV")  # torch caches by name
fetch_raw "$d"  # --download too: the residuals are restored from the embeddings
E=$R/emb.f16.bin; [ -s "$E" ] || [ ! -s "$R/emb.npy" ] || E=$R/emb.npy
download_index() {  # BITS: the stored index, its residuals restored and checked -> $I/<bits>bit
    local b=$1 x=$I/${1}bit w
    [ -e "$x/.restored" ] && return 0
    [ -x "$P/bin/python" ] || die "PLAID's environment is missing ($P): run baseline/plaid/setup.sh first, or set PLAID_ENV"
    fetch "$STORE/$d/plaid/${b}bit/" "$x"
    fetch "$STORE/$d/plaid/${b}bit.residuals.sha256" "$x.residuals.sha256"
    w=${PLAID_RESTORE_WORKERS:-$(awk -v n="$NCPU" '/^MemAvailable/ {w = int($2 / 10485760); if (w < 1) w = 1; print (w < n ? w : n)}' /proc/meminfo)}
    log "plaid $d ${b}bit: restoring the residuals with $w workers (see $x.restore.log)"
    env PATH="$P/bin:$PATH" "$P/bin/python" "$HERE/py/restore_residuals.py" restore "$x" "$E" "$w" > "$x.restore.log" 2>&1 ||
        die "$d: PLAID ${b}-bit residuals (see $x.restore.log)"
    (cd "$x" && sha256sum -c --quiet "$x.residuals.sha256") >> "$x.restore.log" 2>&1 ||
        die "$d: restored PLAID ${b}-bit residuals differ from the paper's (see $x.restore.log)"
    touch "$x/.restored"
    log "plaid $d ${b}bit: $(grep '^RESULT' "$x.restore.log"), SHA-256 equal to the paper's"
}
for b in ${PLAID_BITS:-4 8}; do
    if [ "$download" = --download ]; then download_index "$b"; continue; fi
    [ -s "$I/${b}bit/metadata.json" ] && continue  # written last
    rm -rf "$I/${b}bit"
    [ -x "$P/bin/python" ] || die "PLAID's environment is missing ($P): run baseline/plaid/setup.sh first, or set PLAID_ENV"
    mkdir -p "$I"
    env PATH="$P/bin:$PATH" PYTHONPATH="$HERE/upstream" TORCH_EXTENSIONS_DIR="$X" \
        "$P/bin/python" "$HERE/py/plaid_mvr.py" index "$E" "$R/doclens.bin" "$I" "${b}bit" --nbits "$b" \
        --kmeans-niters 4 --threads "$NCPU" > "$I/${b}bit.log" 2>&1 ||
        die "$d: PLAID ${b}-bit index (see $I/${b}bit.log)"
    log "plaid $d ${b}bit: $(grep '^{"index"' "$I/${b}bit.log" | tail -1)"
done
if [ "${PLAID_COALESCE:-0}" = 1 ]; then
    for b in ${PLAID_BITS:-4 8}; do
        [ -s "$I/${b}bit-coalesced/metadata.json" ] && continue
        rm -rf "$I/${b}bit-coalesced"
        env PATH="$P/bin:$PATH" PYTHONPATH="$HERE/upstream" "$P/bin/python" -m colbert.utils.coalesce \
            --input "$I/${b}bit" --output "$I/${b}bit-coalesced" > "$I/${b}bit-coalesced.log" 2>&1 ||
            die "$d: PLAID ${b}-bit coalesce (see $I/${b}bit-coalesced.log)"
        log "plaid $d ${b}bit: single-chunk copy $I/${b}bit-coalesced"
    done
fi
log "plaid $d: $(for b in ${PLAID_BITS:-4 8}; do printf '%s ' "$I/${b}bit"; done)ready"
