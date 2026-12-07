# Troubleshooting

## Installation

### CMake reports missing AVX-512 features

Use a Linux x86-64 build host with AVX-512 F, BW, DQ, VL, and CD. On Linux, run
`grep -o 'avx512[a-z]*' /proc/cpuinfo | sort -u` to see which features the OS exposes.

### pip reports a compilation error

Read the first compiler or CMake error above pip's summary. Check the CMake version and the
compiler's OpenMP runtime. For Clang on Ubuntu, install LLVM's OpenMP development package
(`libomp-dev`). [Installation requirements](getting-started.md#install).

### Importing or opening an index fails with an instruction-set error

MARS is built with `-march=native`. Rebuild it on the destination host or a host with the same
CPU features. Check the AVX-512 requirements if `mars.Index` reports an unsupported CPU.

## SSD-backed search

### Opening the index fails during io_uring setup

Check whether the host kernel, administrator settings, or container security profile restrict
`io_uring`. On kernels with the setting, `sysctl kernel.io_uring_disabled` reports the host
policy. Try running on the Linux host, or use `all_dram` if the index fits in memory.

### Opening a tier on SSD gives an invalid argument error

SSD tiers use direct I/O (`O_DIRECT`). Move the index to a local filesystem that supports it,
such as ext4 or XFS. [SSD troubleshooting details](../.agents/faq.md#a-tier-on-ssd-cannot-be-opened).

### Search on SSD is slower than expected

Use local NVMe storage and tune with the same placement and concurrency as your workload. To read
from several drives at once, build on a RAID 0 volume or pass one shard root per drive.
[Multi-drive setup](concepts.md#several-drives).

If the I/O counters show frequent fallbacks from registered buffers, check the locked-memory limit
with `ulimit -l`. [SSD and profiling details](../.agents/searching.md#output).

## Tuning and index compatibility

### Search cannot find a tuned setting for the target

Check that the placement, `k`, and number of token embeddings per query match the tuning run.
For example, a setting tuned with 32-token queries applies to 32-token queries. Confirm that
the tuning output lists a reachable target at or above the one requested. When reopening the
index, check that its directory contains `tuning.json`.
[Tuning walkthrough](getting-started.md#tune-and-measure-recall).

### Recall on held-out queries is below the target

Retune on a representative sample of queries and evaluate on a disjoint set. Verify the
ground truth uses the same corpus order, embeddings, and MaxSim definition as your index.
Keep the placement, result count, and kernels consistent between tuning and evaluation.

### MARS rejects an index written by an earlier version

Rebuild the index from its embeddings and document lengths using the version that will serve it.
Follow up by tuning the new index if you use recall targets.
[Build an index](getting-started.md#build-and-search).
