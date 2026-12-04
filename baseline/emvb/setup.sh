#!/bin/bash
# EMVB for this CPU: upstream at the pinned commit with our patches (EMVB has no license, so the code is fetched, not
# vendored), its submodules at their pinned commits, a conda environment (MKL, faiss-cpu 1.8), and the build of
# upstream's driver perf_emvb and our adapter mvr_emvb into $ROOT/build/emvb.
#   baseline/emvb/setup.sh
# Needs zlib headers (cnpy; Ubuntu: zlib1g-dev) and conda, mamba or micromamba (CONDA=...; else micromamba 2.0.5 is
# downloaded).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
[ -e /usr/include/zlib.h ] || die "zlib headers missing (Ubuntu: sudo apt-get install zlib1g-dev)"
U=$HERE/upstream B=$ROOT/build/emvb E=$ROOT/envs/emvb
fetch_upstream "$U" https://github.com/CosimoRulli/emvb 3d0f014b991ef991b017715293058f62886b4907 \
    "$HERE"/patches/0[1235]-*.diff
sub() {  # PATH URL COMMIT
    [ -e "$U/$1/.git" ] || { rm -rf "$U/$1"; git clone -q "$2" "$U/$1"; }
    git -C "$U/$1" checkout -q "$3"
}
sub external/faiss https://github.com/CosimoRulli/faiss dfb4f73384b76ad0b674ed18c35b6c09fa56f2a2
sub external/cnpy https://github.com/rogersce/cnpy.git 4e8810b1a8637695171ed346ce68f6984e585ef4
sub external/cmd_line_parser https://github.com/jermp/cmd_line_parser.git 387761007070b7f6f05759c1faf7f0a90c513b0f
p=$HERE/patches/04-faiss-pq-table-leak.diff
git -C "$U/external/faiss" apply --check "$p" 2>/dev/null && git -C "$U/external/faiss" apply "$p" ||
    git -C "$U/external/faiss" apply --reverse --check "$p" || die "patch 04"
if [ ! -x "$E/bin/python" ]; then
    CONDA=${CONDA:-$(command -v conda || command -v mamba || true)}
    if [ -z "$CONDA" ]; then
        CONDA=$ROOT/build/micromamba; export MAMBA_ROOT_PREFIX=$ROOT/build/micromamba-root
        [ -x "$CONDA" ] || curl -fsSL -o "$CONDA" \
            https://github.com/mamba-org/micromamba-releases/releases/download/2.0.5-0/micromamba-linux-64 && chmod +x "$CONDA"
    fi
    "$CONDA" create -y -p "$E" -c conda-forge mkl-devel mkl-include "faiss-cpu=1.8" numpy "cmake<4" "python=3.11" > /dev/null
fi
mkdir -p "$B"
export PATH=$E/bin:$PATH MKLROOT=$E
cmake -S "$HERE" -B "$B" -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF -DCMAKE_PREFIX_PATH="$E" \
    -DMKL_INTERFACE=lp64 -DMKL_THREADING=gnu_thread > "$B.cmake.log" 2>&1 || die "configure (see $B.cmake.log)"
cmake --build "$B" -j "$NCPU" --target perf_emvb mvr_emvb > "$B.build.log" 2>&1 || die "build (see $B.build.log)"
log "emvb: $B/mvr_emvb, $B/upstream/perf_emvb"
