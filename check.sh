#!/bin/bash
# Check MARS before a commit or release: configure, build (Release), run every test, build and test
# the Python package, and check the C++ formatting and the module layering.
#   ./check.sh [BUILD_DIR]          (default: build-check/ in this folder)
# JOBS sets the build and test parallelism (default: every CPU). CLANG_FORMAT names the clang-format
# binary; without one the format check is skipped (reported, not failed). PYTHON names the Python
# interpreter (default python3); the Python step needs nanobind, NumPy and pytest there, and is
# skipped (reported) without them. It installs nothing: the package is tested from the build folder. Exit status 0 only when
# every step that ran passed.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
B=${1:-$HERE/build-check}; J=${JOBS:-$(nproc 2>/dev/null || echo 4)}
results=(); failed=0
step() {  # step NAME COMMAND...: runs COMMAND, logs to $B/NAME.log, records the outcome
    local name=$1; shift
    if "$@" > "$B/$name.log" 2>&1; then results+=("ok      $name"); return 0; fi
    results+=("FAILED  $name (see $B/$name.log)"); failed=1; return 1
}
summary() {
    echo "== check.sh summary =="
    printf '  %s\n' "${results[@]}"
    [ $failed = 0 ] && echo "check.sh: all checks passed" || echo "check.sh: FAILED"
    exit $failed
}

# The platform MARS needs (cpp/CMakeLists.txt checks the same at configure time).
if [ "$(uname -s)" != Linux ] || [ "$(uname -m)" != x86_64 ]; then
    echo "check.sh: MARS needs Linux on x86-64 with AVX-512 F/BW/DQ/VL/CD (this host: $(uname -s) $(uname -m))." >&2
    echo "          On Windows, run it in WSL2." >&2
    exit 1
fi
missing=""
for f in avx512f avx512bw avx512dq avx512vl avx512cd; do
    grep -qw "$f" /proc/cpuinfo || missing="$missing $f"
done
if [ -n "$missing" ]; then
    echo "check.sh: MARS needs a CPU with AVX-512 F/BW/DQ/VL/CD; this one lacks:$missing." >&2
    echo "          AMX and AVX-512 VNNI are used when present but are not required." >&2
    exit 1
fi

mkdir -p "$B"
generator=(); command -v ninja > /dev/null && generator=(-G Ninja)
py=${PYTHON:-python3}
python_flags=(-DMARS_PYTHON=OFF); with_python=0
if "$py" -c "import nanobind, numpy, pytest" > /dev/null 2>&1; then
    python_flags=(-DMARS_PYTHON=ON "-DPython_EXECUTABLE=$(command -v "$py")"); with_python=1
fi
step configure cmake -S "$HERE" -B "$B" "${generator[@]}" -DCMAKE_BUILD_TYPE=Release "${python_flags[@]}" || summary
step build cmake --build "$B" -j "$J" || summary
step tests ctest --test-dir "$B" -j "$J" --output-on-failure
results[${#results[@]}-1]+=" [$(grep -E 'tests passed|tests failed' "$B/tests.log" | tail -1)]"
cf=${CLANG_FORMAT:-clang-format}
if command -v "$cf" > /dev/null; then
    step format python3 "$HERE/tools/check_format.py" --clang-format "$cf"
else
    results+=("skipped format (no $cf; set CLANG_FORMAT)")
fi
if [ $with_python = 1 ]; then
    # The package as pip would install it: python/mars beside the built module.
    rm -rf "$B/python" && mkdir -p "$B/python/mars" && cp "$HERE"/python/mars/*.py "$B/python/mars/" &&
        cp "$B"/cpp/_core*.so "$B/python/mars/" &&
        step python env PYTHONPATH="$B/python" "$py" -m pytest -q -p no:cacheprovider "$HERE/python/tests"
    results[${#results[@]}-1]+=" [$(grep -E ' passed| failed' "$B/python.log" | tail -1)]"
else
    results+=("skipped python (needs nanobind, NumPy and pytest; set PYTHON)")
fi
step layering python3 "$HERE/tools/check_layering.py"
summary
