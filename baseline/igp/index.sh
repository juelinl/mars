#!/bin/bash
# IGP's eight-bit index for one corpus -> $DATA/<d>/igp/IGP-n_centroid_<C>-n_bit_8, the index search.sh reads
# (C = int(16 sqrt(tokens)): LoTTE 261,052, HotpotQA 269,212, MS MARCO 390,887).
#   baseline/igp/index.sh DATASET [--download] [--bits 4]
# Default, from scratch, the way the paper's indexes were built (README.md), on one machine with one NVIDIA GPU:
#   LoTTE, HotpotQA  py/build_index.py --n-bit 8: upstream's pipeline (k-means of a document sample with faiss on the
#                    GPU, residual cutoffs and weights, every token's nearest centroid on the GPU and residual code).
#   MS MARCO         py/build_index.py --n-bit 4, then py/build_sq_from_vq.py: the eight-bit residuals from that
#                    index's centroids and centroid ids (`codes` on the GPU, `sq` on the CPU). The paper took this
#                    path because the direct eight-bit build did not fit its 120 GB memory limit; the 4-bit index is
#                    deleted afterwards.
# The centroid HNSW graph (M = 64) is not part of the index: search.sh builds it when a search starts.
# Needs: setup.sh run first (the patched upstream code); one NVIDIA GPU (CUDA_VISIBLE_DEVICES, default 0) with a
# CUDA 12 driver; conda, mamba or micromamba (CONDA=...; else micromamba 2.0.5 is downloaded) to create the build
# environment $ROOT/envs/igp-build on first use (torch 2.6.0+cu126, faiss-gpu-cu12 1.14.1.post1; README.md) and the
# IGP module built in it ($ROOT/build/igp-build); the float32 embeddings (136-306 GB, restored by fetch_raw).
# The paper's builds, wall clock (one V100 16 GB, 32 cores of two Xeon Gold 6140, 120 GB memory limit; the build is
# mostly single-threaded; peak RSS from time -v counts memory-mapped embedding pages; GPU memory sampled every 10 s):
#   LoTTE      2 h 40 min, peak RSS 119 GiB, GPU memory 5.3 GB
#   HotpotQA   2 h 27 min, peak RSS 158 GiB, GPU memory 4.5 GB
#   MS MARCO   4-bit build 4 h 23 min (peak RSS 119 GiB, GPU memory 5.8 GB); codes 8.5 min on one A100 80 GB (peak
#              RSS 30 GiB); sq 19 min on 40 cores of an AMD EPYC 9654 (peak RSS 31 GiB)
#   On the paper's i7i machine: not measured.
# --download: the paper's index from the data store ($STORE/<d>/igp/) instead. The store keeps it without
# residual_code_l.npy (94-96% of it), a deterministic CPU function of the token embeddings and the index's small files:
# py/restore_igp.py (numpy only) recomputes it (the residual cutoffs from upstream's fixed-seed k-means sample, checked
# against the stored weight_l.npy before anything is written), and the file must match the SHA-256 in the index's
# MANIFEST.txt. Measured with 32 workers: 3-9 min per index, peak RSS 25-37 GiB (IGP_RESTORE_WORKERS, default
# min(NCPU, 32)).
# --bits 4: IGP's four-bit index instead (-> IGP-n_centroid_<C>-n_bit_4), which only Figure 4 uses (8 of IGP's
# plotted points): py/build_index.py --n-bit 4, the build MS MARCO's eight-bit index starts from (with the four-bit
# index present, that build reuses it instead of building it again).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
d=${1:?usage: baseline/igp/index.sh DATASET [--download] [--bits 4]}; shift
download= bits=8
while [ $# -gt 0 ]; do
    case $1 in
        --download) download=--download; shift ;;
        --bits) bits=${2:?--bits 4 or 8}; shift 2 ;;
        *) die "unknown option $1" ;;
    esac
done
[ "$bits" = 4 ] || [ "$bits" = 8 ] || die "--bits $bits: 4 or 8"
I=$DATA/$d/igp; i=$(bash "$HERE/search.sh" --index-name "$d" "$bits"); i4=${i%_*}_4
if [ "$download" = --download ]; then
    fetch_raw "$d"  # the residual codes are restored from the embeddings
    if [ ! -e "$I/$i/.restored" ]; then
        fetch "$STORE/$d/igp/$i/" "$I/$i"
        py=python3; [ -x "$ROOT/envs/igp/bin/python" ] && py=$ROOT/envs/igp/bin/python
        w=${IGP_RESTORE_WORKERS:-$((NCPU < 32 ? NCPU : 32))}
        log "igp $d: restoring residual_code_l.npy with $w workers (see $I/$i.restore.log)"
        "$py" -I "$HERE/py/restore_igp.py" restore "$I/$i" "$DATA/$d/raw/emb.f16.bin" "$w" > "$I/$i.restore.log" 2>&1 ||
            die "$d: IGP residual codes (see $I/$i.restore.log)"
        want=$(awk '$3 == "./residual_code_l.npy" {print $2}' "$I/$i/MANIFEST.txt")
        got=$(sha256sum "$I/$i/residual_code_l.npy" | cut -d' ' -f1)
        [ -n "$want" ] && [ "$got" = "$want" ] ||
            die "$d: restored residual_code_l.npy differs from the paper's ($got, MANIFEST.txt: $want)"
        touch "$I/$i/.restored"
        log "igp $d: residual_code_l.npy restored, SHA-256 equal to the paper's"
    fi
    log "igp $d: $I/$i ready"; exit 0
fi
[ -d "$I/$i" ] && { log "igp $d: $I/$i exists"; exit 0; }
[ -f "$HERE/upstream/script/data/dataset_io.py" ] || die "upstream code missing: run baseline/igp/setup.sh first"
fetch_raw "$d" fp32
E=$ROOT/envs/igp-build B=$ROOT/build/igp-build W=$I/work R=$DATA/$d/raw

# The build environment: the package set of the paper's build environment at its recorded versions (README.md).
if [ ! -f "$E/.ready" ]; then
    CONDA=${CONDA:-$(command -v conda || command -v mamba || true)}
    if [ -z "$CONDA" ]; then
        CONDA=$ROOT/build/micromamba; export MAMBA_ROOT_PREFIX=$ROOT/build/micromamba-root
        mkdir -p "$ROOT/build"
        [ -x "$CONDA" ] || { curl -fsSL -o "$CONDA" \
            https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-64 &&
            chmod +x "$CONDA"; } || die "micromamba download"
    fi
    log "igp: creating $E (see $E.log)"
    rm -rf "$E" "$B"; mkdir -p "$(dirname "$E")"
    { "$CONDA" create -y -p "$E" --override-channels -c conda-forge python=3.11.15 cxx-compiler=1.11.0 gxx=14.3.0 \
          cmake=4.3.4 ninja=1.13.2 make=4.4.1 pybind11=3.0.3 spdlog=1.17.0 tbb=2023.0.0 tbb-devel=2023.0.0 \
          openblas=0.3.33 eigen=5.0.1 zlib=1.3.2 numpy=2.4.6 pandas=3.0.3 scipy=1.17.1 tqdm=4.68.3 pip &&
      "$E/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cu126 torch==2.6.0 &&
      "$E/bin/python" -m pip install faiss-gpu-cu12==1.14.1.post1; } > "$E.log" 2>&1 || die "environment (see $E.log)"
    touch "$E/.ready"
fi
# upstream's IGP module (residual quantizer) for that environment; it has no CUDA code, so USE_CUDA=OFF
if ! ls "$B"/IGP*.so > /dev/null 2>&1; then
    mkdir -p "$B"
    (export PATH=$E/bin:$PATH CONDA_PREFIX=$E
     cmake -S "$HERE/upstream" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF \
         -DPython_EXECUTABLE="$E/bin/python" > "$B.cmake.log" 2>&1 &&
         cmake --build "$B" --target IGP -j "$NCPU" > "$B.build.log" 2>&1) ||
        die "IGP module (see $B.cmake.log, $B.build.log)"
fi

# as the paper's builds ran: one GPU, OMP_NUM_THREADS=32, upstream's 262,144-token embedding chunks
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} OMP_NUM_THREADS=32 IGP_DATA_MODE=binary \
    IGP_BINARY_MAX_TOKENS_PER_CHUNK=262144
case $CUDA_VISIBLE_DEVICES in *,*) die "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES: name one GPU" ;; esac
gpu=$("$E/bin/python" -c 'import faiss, torch
assert torch.cuda.is_available() and faiss.get_num_gpus() == 1
print("torch", torch.__version__, "faiss", faiss.__version__, "on", torch.cuda.get_device_name(0))') ||
    die "torch or faiss sees no GPU (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES)"
log "igp $d: $gpu"

# upstream's input layout: <root>/<d>/raw/{data.bin,doclens.bin}
mkdir -p "$W/in/$d/raw"
ln -sfn "$R/emb.bin" "$W/in/$d/raw/data.bin"; ln -sfn "$R/doclens.bin" "$W/in/$d/raw/doclens.bin"
build_index() {  # N_BIT -> $W/Index/<d>/IGP-n_centroid_<C>-n_bit_<N_BIT>
    local x=$W/Index/$d/${i%_*}_$1 l=$I/build-n_bit_$1.log
    [ -f "$x.done" ] && return 0
    rm -rf "$x"
    log "igp $d: build_index.py --n-bit $1 (see $l)"
    "$E/bin/python" "$HERE/py/build_index.py" --dataset "$d" --n-bit "$1" --data-root "$W/in" --local-data-root "$W" \
        --module-dir "$B" > "$l" 2>&1 || die "$d: build_index.py (see $l)"
    [ -s "$x/residual_code_l.npy" ] || die "$d: $x missing (see $l)"
    touch "$x.done"
}
if [ "$bits" = 4 ]; then
    build_index 4
    mv "$W/Index/$d/$i" "$I/$i"
elif [ "$d" = msmarco ]; then
    src=$I/$i4  # the four-bit index, if index.sh --bits 4 built it already
    [ -d "$src" ] || { build_index 4; src=$W/Index/$d/$i4; }
    sq=(--dataset "$d" --src "$src" --work "$W/sq" --data-root "$W/in" --upstream "$HERE/upstream")
    if [ ! -s "$W/sq/codes_check.json" ]; then
        log "igp $d: build_sq_from_vq.py codes (see $I/codes.log)"
        "$E/bin/python" "$HERE/py/build_sq_from_vq.py" codes "${sq[@]}" --check-chunks 5 > "$I/codes.log" 2>&1 ||
            die "$d: codes (see $I/codes.log)"
    fi
    chk=$("$E/bin/python" -c 'import json, sys
c = json.load(open(sys.argv[1]))
print("codes check:", c["sample_code_mismatch"], "of", c["sample_vecs"], "sample codes differ from the 4-bit index;",
      "chunks:", [x["mismatch"] for x in c["chunk_checks"]], "(the paper: all 0)")' "$W/sq/codes_check.json") ||
        die "$d: $W/sq/codes_check.json"
    log "igp $d: $chk"
    log "igp $d: build_sq_from_vq.py sq (see $I/sq.log)"
    "$E/bin/python" "$HERE/py/build_sq_from_vq.py" sq "${sq[@]}" --out "$W/sq8" --n-bit 8 \
        --workers $((NCPU < 40 ? NCPU : 40)) --module-dir "$B" > "$I/sq.log" 2>&1 || die "$d: sq (see $I/sq.log)"
    mv "$W/sq8" "$I/$i"
else
    build_index 8
    mv "$W/Index/$d/$i" "$I/$i"
fi
rm -rf "$W"
log "igp $d: $I/$i ready"
