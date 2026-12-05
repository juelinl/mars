# MARS: Multi-Vector Retrieval with Fine-Grained Filtering on CPUs and SSDs

MARS is a multi-vector (ColBERT-style late-interaction) retrieval engine for CPUs that serves its index from DRAM,
from SSD, or from both. It narrows each query's candidates in three stages, each reading one tier of the index: a
scan of one-bit token codes in an IVF, exact one-bit scoring of the candidate documents, and reranking of an adaptive
shortlist with eight-bit residuals read progressively, four bits at a time. AMX and AVX-512 kernels keep the CPU work
small, and a similarity-ordered layout keeps SSD reads few and dense, so the index can live on SSD at a modest cost
in throughput: on the paper's corpora, keeping only the small filtering tiers in memory needs a quarter to a third of
the DRAM of an all-in-memory index.

**Requirements:** Linux with io_uring, an x86-64 CPU with AVX-512 (Intel Xeon Skylake-SP or later, AMD Zen 4 or later;
AMX on Sapphire Rapids and later gives the fastest kernels), CMake 3.24+, Ninja, and a C++20 compiler with OpenMP.
macOS, ARM and CPUs without AVX-512 are not supported. Details: [Getting started](docs/getting-started.md#requirements).

## Quick start

```bash
./build.sh                                                     # build into build/ and run the tests
build/mars_build emb.f16.bin doclens.bin index                 # build an index (docs/data.md: input formats)
build/mars_tune index queries.bin gt.tsv --query-ids train.ids --tiers ram,ram,ssd    # tune targets 0.90 .. 0.99
build/mars_search index queries.bin --query-ids heldout.ids --tiers ram,ram,ssd --target 0.95 > run.out
python3 tools/summarize.py gt.tsv run.out                      # throughput, latency and recall
```

## Documentation

[`docs/`](docs/README.md) has the full documentation: [getting started](docs/getting-started.md),
[concepts](docs/concepts.md), [building an index](docs/building.md), [searching](docs/searching.md),
[tuning](docs/tuning.md), a [command reference](docs/cli.md), the [input](docs/data.md) and
[index](docs/formats.md) formats, the code's [architecture](docs/architecture.md), [design notes](docs/design.md) and
a [FAQ](docs/faq.md).

| Path | What |
|---|---|
| [`cpp/`](cpp/) | the engine (C++20): one static library per module, the programs (`apps/`) and the tests (`tests/`) |
| [`build.sh`](build.sh) | builds the engine and runs its tests |
| [`docs/`](docs/) | the documentation |
| [`tools/`](tools/) | `summarize.py` (results of a search), `check_layering.py` and `check_format.py` (code checks) |

## License

MARS's own code is released under the MIT License ([`LICENSE`](LICENSE)). Third-party code keeps its own license: the
libraries under [`cpp/third_party/`](cpp/third_party/README.md) (liburing MIT or LGPL-2.1, {fmt} MIT)
and the RaBitQ kernels in [`cpp/core/rabitq/`](cpp/core/rabitq/NOTICE.md) (Apache-2.0, FFHT MIT).
