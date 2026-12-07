# MARS

MARS is a multi-vector retrieval engine for ColBERT-style embeddings. It runs on CPUs and
serves indexes from DRAM, SSDs, or both. In hybrid mode (the default), MARS filters candidates
in memory and reads higher-precision codes from SSDs for reranking.

[Read the paper](https://arxiv.org/html/2612.04573v1) · [Citation](#citation)

https://github.com/user-attachments/assets/cfb2043f-b7f7-46ea-aede-1257567b2c41

## Quick start

Install from the source checkout on Linux x86-64 with AVX-512. [Build requirements](docs/getting-started.md#install).

```bash
python -m pip install .
```

Start with a corpus that fits in memory. Encode passages and queries with the same model.
[Input file formats](docs/getting-started.md#prepare-embeddings).

### Set the paths

```python
import os

import mars
import numpy as np

index_dir = "path_to_index_dir"  # Where MARS saves the index
input_dir = "path_to_input_dir"  # Where your .npy files live

emb_path = os.path.join(input_dir, "emb.npy")
doclens_path = os.path.join(input_dir, "doclens.npy")
queries_path = os.path.join(input_dir, "queries.npy")
```

### Build the index once

```python
mars.build(emb_path, doclens_path, out=index_dir)
print(f"Saved index to {index_dir}")
```

`doclens.npy` gives the encoder’s embedding row count for each passage. For lengths `[3, 5, 2]`,
MARS computes the offsets `[0, 3, 8, 10]`.

### Open the saved index and search

In a later session, rerun [Set the paths](#set-the-paths) and start here.

```python
index = mars.Index(index_dir, placement="all_dram")
queries = np.load(queries_path)
ids = index.search_ids(queries, k=10)
```

IDs are zero-based positions in the input corpus, ranked best first for each query.
The Python API also supports [returning passage text](docs/python.md#passage-text) and
[adjusting search settings](docs/python.md#search-settings).

## Documentation

[Getting started](docs/getting-started.md) · [Concepts](docs/concepts.md) · [Python API](docs/python.md) · [C++ library](docs/cpp.md) · [CLI](docs/command-line.md) · [Troubleshooting](docs/faq.md)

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
