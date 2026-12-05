# MARS: Multi-Vector Retrieval with Fine-Grained Filtering on CPUs and SSDs

MARS is a fast multi-vector (ColBERT-style) retrieval engine for CPUs, with Python and C++ APIs. It can keep its index
in DRAM, on SSD, or split between them; by default only the small filtering parts stay in memory, which needs a quarter
to a third of the DRAM of a fully in-memory index.

**Requirements:** Linux, an x86-64 CPU with AVX-512 (Intel Skylake-SP or later, AMD Zen 4 or later), Python 3.9+,
CMake 3.24+ and a C++20 compiler with OpenMP.

## Quick start

```bash
pip install .
```

```python
import mars

mars.build("emb.npy", document_lengths, "index")             # token embeddings and each document's token count
index = mars.Index("index")                                  # the hybrid placement
index.tune(train_queries, train_ground_truth)                # fastest settings per recall target
scores, ids = index.search(queries, k=100, target_recall=0.95)   # queries: (n, 32, dim)
```

See the [documentation](docs/README.md): [getting started](docs/getting-started.md), [concepts](docs/concepts.md),
the [Python API](docs/python.md), the [C++ library](docs/cpp.md), the [command-line tools](docs/command-line.md) and
the [FAQ](docs/faq.md).

## License

MIT ([`LICENSE`](LICENSE)). Third-party code keeps its own license ([details](.agents/third-party.md)): liburing
(MIT or LGPL-2.1) and {fmt} (MIT) in `cpp/third_party/`, and the RaBitQ kernels in `cpp/core/rabitq/` (Apache-2.0, FFHT
MIT; [`NOTICE.md`](cpp/core/rabitq/NOTICE.md) lists MARS's changes).
