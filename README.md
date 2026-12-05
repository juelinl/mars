# MARS: Multi-Vector Retrieval with Fine-Grained Filtering on CPUs and SSDs

MARS is a fast multi-vector (ColBERT-style) retrieval engine for CPUs. It can keep its index in DRAM, on SSD, or
split between them; by default only the small filtering parts stay in memory, which needs a quarter to a third of the
DRAM of a fully in-memory index.

**Requirements:** Linux, an x86-64 CPU with AVX-512 (Intel Skylake-SP or later, AMD Zen 4 or later), CMake 3.24+,
Ninja and a C++20 compiler with OpenMP.

## Quick start

```bash
./build.sh                                                          # build and test
build/mars_build emb.f16.bin doclens.bin index                      # build an index
build/mars_tune index queries.bin gt.tsv --query-ids train.ids      # tune for recall targets
build/mars_search index queries.bin --query-ids test.ids --target 0.95 > run.out
python3 tools/summarize.py gt.tsv run.out                           # throughput, latency, recall
```

See the [documentation](docs/README.md): [getting started](docs/getting-started.md), [concepts](docs/concepts.md),
the [command reference](docs/reference.md) and the [FAQ](docs/faq.md).

## License

MIT ([`LICENSE`](LICENSE)). Third-party code keeps its own license ([details](.agents/third-party.md)): liburing
(MIT or LGPL-2.1) and {fmt} (MIT) in `cpp/third_party/`, and the RaBitQ kernels in `cpp/core/rabitq/` (Apache-2.0, FFHT
MIT; [`NOTICE.md`](cpp/core/rabitq/NOTICE.md) lists MARS's changes).
