# MARS

MARS is a multi-vector retrieval engine that runs on CPUs. It searches ColBERT-style token
embeddings and can serve an index from DRAM, SSD, or both. In the default hybrid mode, MARS
filters candidates in memory and reads higher-precision data from SSD for reranking.

[Read the paper](https://arxiv.org/html/2612.04573v1) · [Citation](#citation)

## Quick start

To try MARS, run the following command from the source checkout on a Linux x86-64 machine with
AVX-512. The Python package requires Python 3.9+, CMake 3.24+, and a C++20 compiler with OpenMP.
See the [installation guide](docs/getting-started.md#install) for the full requirements.

```bash
python -m pip install .
```

For your first search, start with a small corpus that fits in memory. Use the same model for
corpus and query embeddings. The [input guide](docs/getting-started.md#prepare-embeddings) shows
how to prepare the three files in this example.

```python
import mars
import numpy as np

index_dir = "my_mars_index"

# Build once to write the index files.
mars.build("emb.npy", "doclens.npy", out=index_dir)

# Open the saved index for this search or in a later Python session.
index = mars.Index(index_dir, placement="all_dram")
ids = index.search_ids(np.load("queries.npy"), k=10)
```

On later runs, keep the same `index_dir` and start with the `mars.Index(...)` call.
Both `embeddings` and `document_lengths` accept a file path or a NumPy array.

`document_lengths[i]` (stored in `doclens.npy` above) is the number of embedding rows the
encoder produced for passage `i`. Different encoders can produce different row counts for
the same passage.

For three passages with 3, 5, and 2 embedding rows, pass `document_lengths=[3, 5, 2]` to
`mars.build()`. MARS computes the row offsets `[0, 3, 8, 10]` internally.

Results are ordered by score, highest first. Each document ID is its zero-based position in the
input corpus.

Pass `passages=` at build time if you want to save the original text for retrieval. Supply one
string per document in corpus order. [Passage text](docs/python.md#passage-text).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Getting started](docs/getting-started.md) | Prepare embeddings, build an index, and measure recall on held-out queries. |
| [Concepts](docs/concepts.md) | MaxSim, the search pipeline, memory placement, and tuning. |
| [Python API](docs/python.md) | Build, search, tune, and inspect indexes from Python. |
| [C++ library](docs/cpp.md) | Install and link `libmars`, then search an index from C++. |
| [Command-line tools](docs/command-line.md) | Build indexes, benchmark searches, and verify index files. |
| [Troubleshooting](docs/faq.md) | Diagnose build, SSD, and recall issues. |

## Citation

If you find MARS useful in your research, please consider citing [our paper](https://arxiv.org/abs/2612.04573v1).

```bibtex
@misc{liu2026mars,
  title         = {{MARS}: Multi-Vector Retrieval with Fine-Grained Filtering on {CPUs} and {SSDs}},
  author        = {Liu, Juelin and Chen, Yanqi and Qi, Qi and Meliou, Alexandra and Serafini, Marco},
  year          = {2026},
  eprint        = {2612.04573},
  archivePrefix = {arXiv},
  primaryClass  = {cs.DB},
  doi           = {10.48550/arXiv.2612.04573}
}
```

## License

MARS is distributed under the MIT License. Vendored code retains its original licenses.
[License](LICENSE) · [Third-party notices](.agents/third-party.md)
