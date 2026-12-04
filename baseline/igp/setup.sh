#!/bin/bash
# IGP for this CPU: upstream at the pinned commit with our patches (IGP has no license, so the code is fetched, not
# vendored), the measured conda environment (igp: Eigen, OpenBLAS, TBB, pybind11), and upstream's IGP Python module
# built without CUDA -> $ROOT/build/igp.
#   baseline/igp/setup.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
fetch_upstream "$HERE/upstream" https://github.com/DBGroup-SUSTech/multi-vector-retrieval \
    68735eb78068a9c4d51a44ae53f885a81500249f "$HERE"/patches/*.diff
unpack_env igp
P=$ROOT/envs/igp B=$ROOT/build/igp
mkdir -p "$B"
(export PATH=$P/bin:$PATH CONDA_PREFIX=$P
 cmake -S "$HERE/upstream" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DUSE_CUDA=OFF -DPython_EXECUTABLE="$P/bin/python" \
     > "$B.cmake.log" 2>&1 && cmake --build "$B" --target IGP -j "$NCPU" > "$B.build.log" 2>&1) ||
    die "build (see $B.cmake.log, $B.build.log)"
log "igp: $(ls "$B"/IGP*.so)"
