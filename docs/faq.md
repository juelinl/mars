# FAQ

**The build stops with "MARS needs ... AVX-512".** MARS compiles for the CPU it is built on and needs AVX-512 F, BW,
DQ, VL and CD. Build and run on such a machine (Intel Skylake-SP or later, AMD Zen 4 or later).

**mars_search cannot set up io_uring.** The kernel or a container may disable io_uring, or the locked-memory limit may
be too low. Check `sysctl kernel.io_uring_disabled`, run outside restrictive container profiles, and raise
`ulimit -l`.

**`--target` finds no tuned setting.** Run `mars_tune` first, with the same `--tiers` and `--k` you search with.

**Recall on new queries is below the target.** Tune on queries drawn at random from the kind you will serve. Query
files are often ordered by topic, so the first queries of a file are a poor sample.

**An index from an earlier version is refused.** Rebuild it with `mars_build`.
