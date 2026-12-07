# FAQ and troubleshooting

## The build stops: the CPU lacks AVX-512

CMake checks the build machine's CPU before compiling anything, and stops with a message that MARS requires an
AVX-512 F/BW/DQ/VL/CD build host when the CPU lacks one of these instruction sets. MARS has no portable fallback, so it
needs a machine with an Intel Xeon from Skylake-SP on or an AMD CPU from Zen 4 on; `grep -o 'avx512[a-z]*'
/proc/cpuinfo | sort -u` shows what yours has. Because MARS compiles with `-march=native`, build it on the kind of
machine it will run on: a binary built on a newer CPU can crash with an illegal instruction on an older one.

## mars_search fails to set up io_uring

Every read from SSD goes through io_uring, and MARS fails at start-up, rather than falling back to slower reads,
when the kernel refuses to create a ring. The usual causes are an old kernel, io_uring disabled by the
administrator (the `kernel.io_uring_disabled` sysctl on recent kernels), or a container whose seccomp profile blocks
the io_uring system calls (Docker's default profile does); run MARS on the host, or allow io_uring in the container.
A search with every tier in DRAM (`--tiers ram,ram,ram`) reads nothing from SSD once it has loaded.

With the `i7i` device profile, or a profile that asks for `fixed_buffers`, MARS also registers its read buffers with
io_uring, which pins them in memory and counts against the locked-memory limit (`ulimit -l`). When the limit is too
low, a buffer stays unregistered and its reads still work, a little slower; the `[URING]` line counts reads into
registered buffers and their fallbacks. Raising the limit (for example
`ulimit -l unlimited`, or `memlock` in `/etc/security/limits.conf`) avoids the fallback.

## A tier on SSD cannot be opened

Tiers on SSD are read with O_DIRECT, which bypasses the page cache. File systems that do not support it, such as
some network file systems, refuse to open the files (usually with "Invalid argument"). Keep an index whose tiers you
serve from SSD on a local file system such as ext4 or XFS on an NVMe drive, or serve the tiers from DRAM with
`--tiers ram,ram,ram`.

## An index built by an earlier version is refused

Opening an index checks every file's format and its identity hashes, and refuses files written by research versions
of MARS that used other layouts (for example IVF files with stored factors or delta-coded document ids, or residual
files hashed over 32-bit positions). The fix is to rebuild the index with `mars_build`; if you want the same layout
as before, pass the old index's placement orders (`orders/doc.*.u32` and `orders/ivf.*.u32`) to the build
([Building an index](building.md#configuration)).

## `--target` says no tuned setting reaches the target

`mars_search --target T` reads the settings `mars_tune` wrote for the same `--tiers` and `--k`. Run `mars_tune` for
that placement and k first; the error lists the targets that were tuned. A target is also missing when `mars_tune`
found it unreachable, which it reports in its `[RESULT]` lines: no setting on its search grid reached the required
recall, and the nearest lower target that was reached is the one to serve.

## Recall on new queries is below the target

`mars_tune` guarantees the required recall on its training queries, and a small margin covers the usual gap to new
queries. A larger shortfall almost always means the training queries do not look like the served ones: tune on a
random sample of the queries you will serve, not on the first queries of a file that may be ordered by topic or
source ([Tuning](tuning.md#tune-for-recall-targets)). Also check that the serving run uses the placement, `--k` and
kernels the tuning used; recall depends on the kernels, since the plain AVX-512 kernels quantize the query
differently from AMX and VNNI. With fewer than a few hundred training queries, the measured recall itself is noisy.

## SSD throughput drifts during a long run

NVMe drives read data that was written recently faster than data that has sat through sustained load, and a drive's
throughput can slide over minutes of heavy reading as its internal state settles. Numbers measured right after
building or copying an index can therefore be higher than what the drives sustain. Warm up with `--warmup`, measure
over long enough passes, and when comparing settings, interleave their runs (a plan file runs every setting in one
process; `--passes` repeats them) so that drift affects all of them alike.

## Two builds of the same corpus differ

The document order comes from a nearest-neighbour graph built by racing threads, so two builds place documents
differently and their files and hashes differ, although they search equally well. To reproduce an index byte for
byte, build it at its own placement orders ([Building an index](building.md#configuration)).

## Results differ between two machines

The scoring kernels depend on the CPU: AMX and AVX-512 VNNI return the same documents (except for the hybrid
placement's high-plane pass, which uses an int8 query only with AMX), while plain AVX-512 refines alike but reranks
in floating point rather than with the int16 query, and returns slightly different documents. Pass the same `--kernels` on both machines to
compare like with like. The device profile never changes results, only the bytes read.

## Memory use is higher than expected

A search holds its resident tiers, plus working memory that grows with the number of lanes. On a machine with more
than one socket, bind the process to one memory node (`numactl --cpunodebind=N --membind=N`); otherwise the kernel may
place the resident tiers on the far node, and every access to them pays for the trip. `[LOAD]` and `[LOAD-STEPS]`
report what the load took.
