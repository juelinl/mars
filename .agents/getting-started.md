# Getting started

This page takes you from a fresh checkout to a tuned index that answers queries at a recall you choose. It assumes
you already have token embeddings for a corpus and for some queries; [Input data](data.md) describes the files, and
the last section below says where to get a small sample to try MARS on.

## Requirements

MARS is written for Linux servers with recent x86-64 CPUs and NVMe drives, and it does not fall back to slower
portable code when the hardware it expects is missing.

**CPU.** The build needs a CPU with AVX-512 F, BW, DQ, VL and CD: Intel Xeon from Skylake-SP (2017) on, or AMD from
Zen 4 on. MARS compiles with `-march=native`, so it must be built on the kind of machine it runs on. Two further
instruction sets are used when the CPU has them and are chosen at run time: AVX-512 VNNI (Intel Cascade Lake and
later, AMD Zen 4) and AMX-INT8 (Intel Sapphire Rapids and later), which gives the fastest kernels and is what the
paper measured. On a CPU without AVX-512 (older AMD processors, many laptops and desktops, any ARM machine) the
configure step stops with an error; see the [FAQ](faq.md#the-build-stops-the-cpu-lacks-avx-512).

**Operating system.** Linux with io_uring (a 5.x kernel or later), which every read from SSD goes through; MARS is tested on Ubuntu 22.04 and 24.04. macOS and Windows are not supported. WSL2 may work on a CPU with AVX-512,
but it is untested, and its virtual disks will not show the SSD performance MARS is designed for.

**Tools.** CMake 3.24 or later, Ninja, a C++20 compiler with OpenMP (tested with GCC 12 and 13, and with clang 18 and 23 and LLVM's OpenMP runtime; all write the same index files), and python3 (standard
library only) for the scripts in `tools/`. liburing and {fmt} are vendored, so nothing else needs installing.

**Storage and memory.** How much DRAM a search needs depends on where its tiers live (the
[placements](concepts.md#tiers-and-placements)). On the paper's three main corpora (266 to 597 million tokens) at Recall@100
0.95, keeping every tier in DRAM took 44 to 111 GiB at peak, the hybrid placement 15 to 27 GiB, and keeping every tier
on SSD 1.2 to 1.9 GiB (the paper's Table 4). Building one of these indexes took 3 to 6.3 minutes and 16 to 36 GiB of
DRAM, and the index takes 49 to 110 GiB on disk (Table 8). Placements with tiers on SSD want NVMe drives; MARS can
stripe an index over several of them.

## Build MARS

```bash
./build.sh                 # Release build into build/, then the tests; JOBS=N limits the parallelism
```

`build.sh` configures with CMake, builds, and runs the test suite; the logs of each step stay in `build/`. The four
programs land in `build/` too:

| Program | What it does |
|---|---|
| `mars_build` | builds an index from token embeddings |
| `mars_tune` | finds the fastest search setting for each recall target, using training queries with known answers |
| `mars_search` | searches an index with a file of queries and prints one JSON row per query |
| `mars_bundle` | prints an index's manifest (`info`) and checks its files' hashes (`verify`) |

## A first index, end to end

The walkthrough uses five input files, whose formats [Input data](data.md) gives in full:

| Name | File |
|---|---|
| `EMB` | the corpus's token embeddings: `emb.f16.bin`, `emb.bin` or `emb.npy` |
| `DOCLENS` | `doclens.bin`, the number of tokens of each document |
| `QUERIES` | `queries.bin`, the query embeddings (16, 32 or 64 tokens per query; ColBERTv2: 32) |
| `GT` | `gt.tsv`, each query's exact MaxSim top 100 |
| `train.ids`, `heldout.ids` | two disjoint lists of query ids (one per line) that split the queries |

**1. Build the index.** `mars_build` reads the embeddings once, partitions the tokens, orders the documents and writes
the index directory:

```bash
build/mars_build $EMB $DOCLENS index
```

The defaults are the configuration the paper used, with the IVF partition sized from the corpus, so there is nothing
to choose for a first build. [Building an index](building.md) covers the options, including striping the index over
several drives.

**2. Split the queries.** Tuning measures recall on queries with known answers, so it needs ground truth for a set of
queries that look like the ones you will serve, and a second, disjoint set to check the result on. Draw the split at
random: query files are often ordered by topic or source, and a split by position then tunes on one kind of query
and serves another.

```bash
python3 -c "
import random, struct
q = struct.unpack('<i', open('$QUERIES', 'rb').read(4))[0]
ids = random.Random(7).sample(range(q), q)
n = min(1000, q // 2)
open('train.ids', 'w').writelines(f'{i}\\n' for i in sorted(ids[:n]))
open('heldout.ids', 'w').writelines(f'{i}\\n' for i in sorted(ids[n:]))"
```

**3. Tune.** Choose the placement you will serve with, then let `mars_tune` find the fastest setting for each recall
target from 0.90 to 0.99. It writes what it found into `index/tuning.json`, along with a fitted error scale for the
adaptive shortlist; on a corpus of a few hundred thousand documents this takes about ten minutes.

```bash
build/mars_tune index $QUERIES $GT --query-ids train.ids --tiers ram,ram,ssd
```

Tune with the same `--threads` and `--lanes` you will serve with, because the fastest setting depends on them.
[Tuning](tuning.md) explains the choice of placement and what `mars_tune` does.

**4. Search and check the recall.** `--target 0.95` runs the setting tuned for Recall@100 0.95 in this placement;
`tools/summarize.py` reports the throughput, latency and recall against the ground truth:

```bash
build/mars_search index $QUERIES --query-ids heldout.ids --tiers ram,ram,ssd --target 0.95 > run.out
python3 tools/summarize.py $GT run.out
```

On the held-out queries the recall should land at or just above the target. [Searching](searching.md) describes
every option and the output.

## A sample corpus

> **TODO:** a public sample (a slice of LoTTE with its embeddings, queries and ground truth) and a script that
> downloads it are not published yet. Until then, the walkthrough above needs your own embeddings: encode the corpus
> and the queries with a ColBERT-style model and compute the ground truth as [Input data](data.md) describes.
