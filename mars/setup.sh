#!/bin/bash
# Build MARS (Release) into $ROOT/build/mars and run its tests.
#   mars/setup.sh
# Needs Linux with io_uring, x86-64 with AVX-512 (AMX-INT8/BF16 for the paper's kernels), CMake >= 3.24, Ninja, a
# C++20 compiler with OpenMP (the paper: GCC 13 on Ubuntu 24.04), numactl, and python3 with numpy; Section 7.3's
# counters (mars_search --pmu-events) also need perf_event access (kernel.perf_event_paranoid <= 2) and perf (to
# resolve the events' encodings on this CPU).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
source "$HERE/../script/sh/common.sh"
[ $# -eq 0 ] || die "usage: mars/setup.sh"
B=$ROOT/build/mars; mkdir -p "$B"
grep -q amx_bf16 /proc/cpuinfo || log "no AMX on this CPU: run with KERNELS=auto (the best this CPU has; not the paper's kernels)"
cmake -S "$HERE" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release > "$B.cmake.log" 2>&1 || die "configure (see $B.cmake.log)"
cmake --build "$B" -j "$NCPU" > "$B.build.log" 2>&1 || die "build (see $B.build.log)"
(cd "$B" && ctest -j "$NCPU" > "$B.ctest.log" 2>&1) || die "tests (see $B.ctest.log)"
log "mars: $(grep -E 'tests passed|tests failed' "$B.ctest.log"); binaries in $B"
