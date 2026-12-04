#!/bin/bash
# WARP's index for one corpus in WARP's own setting -> $DATA/<d>/warp/xtr-4bit (what search.sh reads): XTR token
# embeddings of the corpus (google/xtr-base-en, WARP's encoder), indexed by WARP's indexer with 4-bit residuals.
# Both modes also fetch the XTR evaluation queries and their exact top-100 into $DATA/<d>/xtr/ (queries.bin, gt.tsv;
# dataset inputs, like LEMUR's training set; REPRODUCE.md says how they were made) and the corpus's relevance labels.
#   baseline/warp/index.sh DATASET [--download]
# Default, from scratch, on one machine with one NVIDIA GPU (search.sh's setup.sh is not needed for it):
#   1. XTR embeddings, unless $DATA/<d>/xtr/emb.bin exists: py/xtr_encode.py docs over the corpus's text collection
#      (XTR_COLLECTION=<file>, one `id<TAB>text` line per document in document order; REPRODUCE.md lists the files) in
#      8 shards, merged into emb.bin + doclens.bin (float32: LoTTE 262 GB, HotpotQA 209 GB, MS MARCO 390 GB), then
#      checked against WARP's own padded encoding on 68 documents. Environment $ROOT/envs/xtr (created on first use).
#   2. py/warp_mvr.py index: upstream's indexer (spherical faiss k-means on the GPU, 262,144 centroids, nbits 4, its
#      defaults) and upstream's convert_index with the lean final repacking. Environment $ROOT/envs/warp-gpu (created
#      on first use); the indexer compiles upstream's CUDA extensions, so it needs nvcc 11.x (CUDA_HOME, or nvcc on
#      PATH) and a host compiler nvcc accepts (CC, CXX; the paper's builds: CUDA 11.8 with gcc 9.4).
# Measured for the paper's indexes (a GPU cluster, one NVIDIA L40S, 16 cores; peak RSS counts the memory-mapped
# embeddings):
#   encoding   8 shards per corpus, each on its own L40S (LoTTE / HotpotQA / MS MARCO): 13-16 / 9-12 / 17-18 min per
#              shard (shards 0 and 7), so about 2 / 1.4 / 2.3 GPU hours per corpus
#   index      1 h 07 min (HotpotQA), 1 h 50 min (MS MARCO), peak RSS 198 / 296 GiB; LoTTE 1 h 19 min until upstream's
#              repacking was killed at the 240 GB limit (238 GiB; py/warp_mvr.py repack then finished it, and index
#              now repacks that way); index directory 96 / 78 / 143 GB, of which search reads 68 / 54 / 101 GB
# Other GPUs and the paper's search machine: not measured. k-means on a GPU is not bit-reproducible: a rebuilt index
# differs from the paper's file by file (compare recall and relevance, not checksums).
# --download: the paper's index from the store ($STORE/<d>-xtr/warp/4bit/: the files search reads) instead.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/warp/index.sh DATASET [--download]}; download=${2:-}
case $download in "" | --download) ;; *) die "usage: baseline/warp/index.sh DATASET [--download]" ;; esac
X=$DATA/$d/xtr I=$DATA/$d/warp/xtr-4bit S=$STORE/$d-xtr/raw
fetch_raw "$d" queries  # the corpus's relevance labels (raw/qrels.tsv; HotpotQA raw/test/qrels.tsv), also XTR's
[ "$d" = hotpot ] && S=$S/test  # HotpotQA's evaluation queries: the BEIR test split
fetch "$S/queries.bin" "$X/queries.bin"; fetch "$S/gt.tsv" "$X/gt.tsv"

if [ "$download" = --download ]; then
    fetch "$STORE/$d-xtr/warp/4bit/" "$I"
    log "warp $d: $I ready"; exit 0
fi
[ -s "$I/warp_mvr.json" ] && { log "warp $d: $I exists"; exit 0; }  # written last

# mkenv DIR REQUIREMENTS INDEX_URL CONDA_ARGS...: a build environment, created on first use with conda, mamba or
# micromamba (CONDA=...; else micromamba 2.0.5 is downloaded) as `create -y -p DIR CONDA_ARGS...`, then the pip freeze
# REQUIREMENTS installed into it as is (--no-deps; INDEX_URL: an extra package index, or empty).
mkenv() {
    local e=$1 req=$2 url=$3 extra=(); shift 3
    [ -f "$e/.ready" ] && return 0
    [ -n "$url" ] && extra=(--extra-index-url "$url")
    CONDA=${CONDA:-$(command -v conda || command -v mamba || true)}
    if [ -z "$CONDA" ]; then
        CONDA=$ROOT/build/micromamba; export MAMBA_ROOT_PREFIX=$ROOT/build/micromamba-root
        mkdir -p "$ROOT/build"
        [ -x "$CONDA" ] || { curl -fsSL -o "$CONDA" \
            https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-64 &&
            chmod +x "$CONDA"; } || die "micromamba download"
    fi
    log "warp: creating $e (see $e.log)"
    rm -rf "$e"; mkdir -p "$(dirname "$e")"
    { "$CONDA" create -y -p "$e" "$@" &&
      "$e/bin/python" -m pip install --no-deps ${extra[@]+"${extra[@]}"} -r "$req"; } > "$e.log" 2>&1 ||
        die "environment $e (see $e.log)"
    touch "$e/.ready"
}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
case $CUDA_VISIBLE_DEVICES in "" | *,*) die "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES: name one GPU" ;; esac

# 1. XTR token embeddings of the corpus
if [ ! -s "$X/emb.bin" ] || [ ! -s "$X/doclens.bin" ]; then
    C=${XTR_COLLECTION:-}
    [ -f "$C" ] || die "$d: no XTR embeddings in $X: set XTR_COLLECTION to the corpus's text collection (REPRODUCE.md)"
    E=$ROOT/envs/xtr
    mkenv "$E" "$HERE/env/requirements-xtr.txt" https://download.pytorch.org/whl/cu121 \
        --override-channels -c conda-forge python=3.11 numpy=2.4.6 packaging pip
    xtr() { "$E/bin/python" "$HERE/py/xtr_encode.py" "$@"; }
    noids=(); [ "$d" = hotpot ] && noids=(--no-id-check)  # HotpotQA's id column is not the line number
    mkdir -p "$X/shards"
    for i in 0 1 2 3 4 5 6 7; do
        [ -f "$X/shards/part.$i.emb.f32" ] && continue  # a finished shard (written under .tmp, renamed at the end)
        log "warp $d: XTR encoding, shard $i of 8 (see $X/shards/encode.$i.log)"
        xtr docs "$C" "$X/shards/part" --shard "$i" --shards 8 ${noids[@]+"${noids[@]}"} \
            > "$X/shards/encode.$i.log" 2>&1 ||
            die "$d: XTR encoding shard $i (see $X/shards/encode.$i.log)"
    done
    xtr merge "$X" "$X/shards/part" 8 > "$X/merge.log" 2>&1 || die "$d: merge (see $X/merge.log)"
    xtr check "$C" "$X" --docs 64 ${noids[@]+"${noids[@]}"} > "$X/check.log" 2>&1 || die "$d: check (see $X/check.log)"
    log "warp $d: $(tail -1 "$X/merge.log"); $(tail -1 "$X/check.log")"
    rm -rf "$X/shards"
fi

# 2. WARP's index over them
E=$ROOT/envs/warp-gpu
mkenv "$E" "$HERE/env/requirements-warp.txt" "" -c pytorch -c nvidia -c conda-forge python=3.8 \
    "pytorch=1.13.1=*cuda11.7*" pytorch-cuda=11.7 faiss-gpu=1.7.4 gxx=9.4.0 pip
if [ -z "${CUDA_HOME:-}" ]; then
    command -v nvcc > /dev/null || die "no nvcc: set CUDA_HOME to a CUDA 11.x toolkit (the indexer compiles CUDA code)"
    CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")"); export CUDA_HOME
fi
mkdir -p "$DATA/$d/warp"; t=$SECONDS
log "warp $d: WARP index (see $DATA/$d/warp/xtr-4bit.log)"
env PATH="$E/bin:$PATH" CPATH="$E/include${CPATH:+:$CPATH}" PYTHONPATH="$HERE/upstream" PYTHONUNBUFFERED=1 \
    TORCH_EXTENSIONS_DIR="$ROOT/build/torch_ext_warp_gpu" "$E/bin/python" "$HERE/py/warp_mvr.py" index \
    "$X/emb.bin" "$X/doclens.bin" "$DATA/$d/warp" xtr-4bit --nbits 4 > "$DATA/$d/warp/xtr-4bit.log" 2>&1 ||
    die "$d: WARP index (see $DATA/$d/warp/xtr-4bit.log)"
[ -s "$I/warp_mvr.json" ] || die "$d: no $I/warp_mvr.json (see $DATA/$d/warp/xtr-4bit.log)"
log "warp $d: index in $(((SECONDS - t) / 60)) min: $(grep '^{"index"' "$DATA/$d/warp/xtr-4bit.log" | tail -1)"
