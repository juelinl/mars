#!/bin/bash
# GEM's index for one corpus -> $DATA/<d>/gem/<index>: graph.bin and the prep files search.sh reads
# (fine_centroids.npy, codes.npy, lengths.npy, coarse_centroids.npy, coarse_cluster_info.txt), plus the float32 token
# embeddings GEM keeps in memory to rerank with ($DATA/<d>/raw/emb.bin).
#   baseline/gem/index.sh DATASET [--download]
#
# From scratch (the default), the graph build takes 1-3 days per corpus. --download fetches the paper's index instead
# ($STORE/<d>/gem/<index>/, 1.9 / 2.8 / 4.9 GB for LoTTE / HotpotQA / MS MARCO).
#
# Stages, as the paper's indexes were built (REPRODUCE.md):
#   prep   one NVIDIA GPU and the CPU: py/gem_prep.py --gpu in $ROOT/envs/gem-prep (created here when missing). Fine
#          codebook of K = 262,144 centroids by spherical k-means on the GPU (py/kmeans_cupy.py: 20 iterations over
#          256 K = 67,108,864 sampled tokens), each token's nearest centroid, then upstream's coarse stage on the CPU:
#          the fine centroids clustered into C graph clusters, each document put in its R best clusters by TF-IDF.
#          LoTTE and HotpotQA C = 10,240, R = 6; MS MARCO C = 40,960, R = 3 (the index name k<K>-c<C>-r<R>-...).
#   graph  CPU only, setup.sh's gem_mvr: gem_mvr build --m 24 --ef-construction 80 --seed 100 on $NCPU threads, with
#          the distance budget raised to 300 GB for the dense K x K centroid table (275 GB).
# Hardware. Prep: a GPU with about 40 GB of free memory (the 34 GB token sample and a 4 GB score block stay on it)
#   and a driver for CUDA 12.9 (575 or newer); host RSS peaked at 192 / 200 / 345 GiB, mostly pages of the
#   memory-mapped emb.bin. Graph: about 260 GiB of host memory (peaks measured: HotpotQA 261 GiB, MS MARCO 267 GiB;
#   LoTTE's paper build also loaded the float32 vectors, 386 GiB), no GPU.
# Time of the paper's builds (wall clock; other hardware not measured):
#   prep   one GH200 (96 GB, 72 Arm cores): LoTTE 1.7 h, HotpotQA 1.6 h, MS MARCO 3.2 h
#   graph  LoTTE 37.6 h and HotpotQA 29.5 h on 64 CPUs, MS MARCO 9.5 h on 192 CPUs (AMD EPYC 9654)
# A rerun skips finished stages (fine codebook and codes, coarse stage, graph); an interrupted graph build starts
# over. Work files go to $DATA/<d>/gem/<index>.work, renamed to <index> when complete; logs <index>.{prep,graph}.log.
# The result has the paper's configuration but not its exact bytes (GPU arithmetic, parallel graph insertion).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/gem/index.sh DATASET [--download]}; download=${2:-}
i=$(bash "$HERE/search.sh" --index-name "$d")
G=$DATA/$d/gem R=$DATA/$d/raw E=$ROOT/envs/gem-prep B=$ROOT/build/gem/gem_mvr
fetch_raw "$d" fp32
if [ "$download" = --download ]; then fetch "$STORE/$d/gem/$i/" "$G/$i"; log "gem $d: $G/$i ready"; exit 0; fi
[ -e "$G/$i" ] && { log "gem $d: $G/$i exists"; exit 0; }
[[ $i =~ ^k([0-9]+)-c([0-9]+)-r([0-9]+)-m([0-9]+)-efc([0-9]+)$ ]] || die "index name $i"
K=${BASH_REMATCH[1]} C=${BASH_REMATCH[2]} TOPR=${BASH_REMATCH[3]} M=${BASH_REMATCH[4]} EFC=${BASH_REMATCH[5]}
[ -x "$B" ] && [ -d "$HERE/upstream/python/gem_preprocess" ] || die "run baseline/gem/setup.sh first"
W=$G/$i.work
mkdir -p "$W"

# The prep environment: the paper's versions from conda-forge (its linux-64 or linux-aarch64 builds).
prep_env() {
    [ -e "$E/.created" ] && return 0
    local conda=${CONDA:-$(command -v conda || command -v mamba || true)} arch
    if [ -z "$conda" ]; then
        case $(uname -m) in x86_64) arch=64 ;; aarch64) arch=aarch64 ;; *) die "no micromamba for $(uname -m)" ;; esac
        conda=$ROOT/build/micromamba; export MAMBA_ROOT_PREFIX=$ROOT/build/micromamba-root
        [ -x "$conda" ] || { mkdir -p "$ROOT/build" && curl -fsSL -o "$conda" \
            "https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-$arch" &&
            chmod +x "$conda"; } || die "micromamba download"
    fi
    mkdir -p "$ROOT/envs" && rm -rf "$E"
    "$conda" create -y -p "$E" --override-channels -c conda-forge python=3.11.16 numpy=1.26.4 faiss-cpu=1.9.0 \
        cupy=13.6.0 cuda-version=12.9 libopenblas=0.3.34 > "$E.log" 2>&1 || die "prep environment (see $E.log)"
    touch "$E/.created"
}

if [ ! -e "$W/.prep.done" ]; then
    prep_env
    "$E/bin/python" -s -c 'import cupy; cupy.cuda.runtime.getDeviceCount()' > /dev/null 2>&1 ||
        die "prep needs an NVIDIA GPU that CuPy sees (or use --download)"
    # an interrupted coarse stage: upstream refuses to overwrite its outputs (finished fine outputs are kept)
    rm -f "$W"/{coarse_centroids.npy,coarse_cluster_labels.npy,init_cluster_info.txt,coarse_cluster_info.txt}
    log "gem $d: prep (fine k-means K = $K on the GPU, codes, coarse stage C = $C, top_r $TOPR) -> $G/$i.prep.log"
    { "$E/bin/python" -s -c 'import numpy, faiss, cupy; p = cupy.cuda.runtime.getDeviceProperties(0)
print("numpy", numpy.__version__, "faiss", faiss.__version__, "cupy", cupy.__version__, "cuda",
      cupy.cuda.runtime.runtimeGetVersion(), p["name"], p["totalGlobalMem"] >> 20, "MiB")'
      OMP_NUM_THREADS=$NCPU "$E/bin/python" -s "$HERE/py/gem_prep.py" "$R/emb.bin" "$R/doclens.bin" "$W" --gpu \
          --fine "$K" --graph-clusters "$C" --top-r "$TOPR" --threads "$NCPU"
    } >> "$G/$i.prep.log" 2>&1 || die "$d: prep (see $G/$i.prep.log)"
    rm -f "$W/init_cluster_info.txt" "$W/coarse_cluster_labels.npy"  # neither the build nor the search reads them
    touch "$W/.prep.done"
fi
case $d in lotte) paper=14,571,680 ;; hotpot) paper=31,393,484 ;; msmarco) paper=26,525,452 ;; *) paper=- ;; esac
log "gem $d: $(wc -w < "$W/coarse_cluster_info.txt" | tr -d ' ') cluster memberships (the paper's index: $paper)"

if [ ! -s "$W/graph.bin" ]; then
    rm -f "$W/graph.bin.part"
    log "gem $d: graph (M = $M, efConstruction $EFC, $NCPU threads; 1-3 days) -> $G/$i.graph.log"
    OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU GEM_BUILD_PROGRESS=64 "$B" build "$R/emb.bin" "$R/doclens.bin" \
        "$W" "$W/graph.bin.part" --m "$M" --ef-construction "$EFC" --seed 100 --threads "$NCPU" \
        --distance-budget 300000000000 > "$G/$i.graph.log" 2>&1 || die "$d: graph build (see $G/$i.graph.log)"
    mv "$W/graph.bin.part" "$W/graph.bin"
    log "gem $d: $(grep '^\[BUILD\]' "$G/$i.graph.log" | sed 's/ graph=.*//')"
fi
mv "$W" "$G/$i" && rm -f "$G/$i/.prep.done"
log "gem $d: $G/$i ready"
