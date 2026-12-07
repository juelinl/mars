#!/bin/bash
# Build MARS (Release) and run its tests.
#   ./build.sh [BUILD_DIR]          (default: build/ in this folder)
# Needs Linux with io_uring, x86-64 with AVX-512 (AMX-INT8/BF16 for the fastest kernels), CMake >= 3.24, Ninja and a
# C++20 compiler with OpenMP (tested: GCC 12 and 13 on Ubuntu 22.04 and 24.04). liburing, fmt and Eigen are vendored (cpp/third_party).
# The programs end up in BUILD_DIR: mars_build, mars_search, mars_tune, mars_bundle (.agents/cli.md). JOBS sets the
# parallelism (default: every CPU). ./check.sh also checks formatting and module layering.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
B=${1:-$HERE/build}; J=${JOBS:-$(nproc)}
log() { echo "[$(date -u +%FT%T)] $*" >&2; }
die() { log "ERROR: $*"; exit 1; }
mkdir -p "$B"
grep -q amx_bf16 /proc/cpuinfo 2>/dev/null || log "no AMX on this CPU: mars_search --kernels auto picks the best kernels it has"
cmake -S "$HERE" -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release > "$B/cmake.log" 2>&1 || die "configure (see $B/cmake.log)"
cmake --build "$B" -j "$J" > "$B/build.log" 2>&1 || die "build (see $B/build.log)"
(cd "$B" && ctest -j "$J" > "$B/ctest.log" 2>&1) || die "tests (see $B/ctest.log)"
log "mars: $(grep -E 'tests passed|tests failed' "$B/ctest.log"); programs in $B"
