# tests

One fast test per component, registered with CTest (`ctest` in the build directory, or `./check.sh`). Kernel tests
compare each instruction set against its scalar reference and skip (pass) when the CPU lacks it: AMX tests need an
AMX machine to run.

`golden_test` is the end-to-end check: a synthetic index built at fixed orders and searched in all three placements
with the AVX-512 kernels must reproduce the tier-file hashes and ids stored in `golden/`. Regenerate them on purpose
with `golden_test golden --update` (from this directory's build output) and say why in the commit.
