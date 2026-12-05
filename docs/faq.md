# FAQ

**The build stops with "MARS needs ... AVX-512".** MARS compiles for the CPU it is built on and needs AVX-512 F, BW,
DQ, VL and CD. Build and run on such a machine (Intel Skylake-SP or later, AMD Zen 4 or later).

**`pip install .` fails while compiling.** The package builds MARS from source: it needs CMake 3.24 or later and a
C++20 compiler with OpenMP (GCC 12 or later, or clang 18 or later with LLVM's OpenMP runtime, `libomp-dev` on Ubuntu),
on Linux with an AVX-512 CPU. The error above the pip summary says which step failed.

**`import mars` fails with "Illegal instruction", or `mars.Index` raises `UnsupportedError`.** MARS was compiled on a
machine with other CPU features (it uses `-march=native`), or this CPU lacks AVX-512. Reinstall it on this machine.

**An index on SSD searches slowly.** Check that the drive is local NVMe (not a network volume), stripe large indexes
over several drives with `shard_roots` at build time, and tune for the placement you serve with.

**Searching an index on SSD fails to set up io_uring.** The kernel or a container may disable io_uring, or the locked-memory limit may
be too low. Check `sysctl kernel.io_uring_disabled`, run outside restrictive container profiles, and raise
`ulimit -l`.

**A search at a recall target finds no tuned setting.** Tune first (`index.tune`, or `mars_tune`), in the placement and
with the k you search with.

**Recall on new queries is below the target.** Tune on queries drawn at random from the kind you will serve. Query
files are often ordered by topic, so the first queries of a file are a poor sample.

**An index from an earlier version is refused.** Rebuild it (`mars.build` or `mars_build`).
