#!/bin/bash
# GEM for this CPU: upstream at the pinned commit with our patches (GEM has no license, so the code is fetched, not
# vendored), the measured conda environment (gem: OpenBLAS, CMake), and the adapter gem_mvr built with upstream as a
# subproject, -march=native -> $ROOT/build/gem.
#   baseline/gem/setup.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../../script/sh/common.sh"
fetch_upstream "$HERE/upstream" https://github.com/sigmod26gem/sigmod26gem ee69e35e7026240f6ed50a42c5bafa19425241b2 \
    "$HERE"/patches/*.diff
unpack_env gem
P=$ROOT/envs/gem B=$ROOT/build/gem
(export PATH=$P/bin:$PATH CONDA_PREFIX=$P
 cmake -S "$HERE/adapter" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGEM_NATIVE_ARCH=ON -DBUILD_TESTING=OFF \
     -DCMAKE_PREFIX_PATH="$P" -DCMAKE_CXX_COMPILER=/usr/bin/g++ > "$B.cmake.log" 2>&1 &&
 cmake --build "$B" -j "$NCPU" > "$B.build.log" 2>&1) || die "build (see $B.cmake.log, $B.build.log)"
log "gem: $B/gem_mvr"
