# Getting started

## Requirements

Linux with io_uring, an x86-64 CPU with AVX-512 (Intel Skylake-SP or later, AMD Zen 4 or later), CMake 3.24+, Ninja,
and a C++20 compiler with OpenMP. AMX (Intel Sapphire Rapids and later) gives the fastest kernels.

```bash
./build.sh            # builds into build/ and runs the tests
```

## Input files

| File | Contents |
|---|---|
| `emb.f16.bin` | the corpus's token embeddings: `int32 N`, `int32 D`, then `N x D` float16 (or `emb.bin` with float32, or an `.npy` array) |
| `doclens.bin` | `int32 M`, then each document's token count (`M` int32 values summing to `N`) |
| `queries.bin` | `int32 Q`, `int32 32`, `int32 D`, then `Q x 32 x D` float32: 32 tokens per query |
| `gt.tsv` | for tuning and checking recall: `query document rank` per line, each query's exact top 100 |

Encode documents and queries with the same ColBERT-style model (ColBERTv2: 128 dimensions).

## Build, tune, search

```bash
build/mars_build emb.f16.bin doclens.bin index                     # build the index
build/mars_tune index queries.bin gt.tsv --query-ids train.ids     # find the fastest settings
build/mars_search index queries.bin --query-ids test.ids --target 0.95 > run.out
python3 tools/summarize.py gt.tsv run.out                          # throughput, latency, recall
```

- `mars_build` uses the paper's configuration; there is nothing to choose for a first build.
- `mars_tune` finds, for each recall target from 0.90 to 0.99, the fastest setting, and stores it in the index.
  Tune on a random sample of queries like the ones you will serve (`train.ids`: one query id per line), and check on
  others (`test.ids`).
- `mars_search --target 0.95` runs the setting tuned for Recall@100 0.95. Each line of `run.out` is one query's result.

The default placement is the hybrid: the residual planes on SSD, everything else in DRAM. [Concepts](concepts.md)
explains the placements, and the [command reference](reference.md) lists every option.
