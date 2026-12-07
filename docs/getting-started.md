# Getting started with Python

Build an index from token embeddings and run a first search. Once search works, use a separate
set of queries to measure how closely MARS matches exact retrieval.

## Install

| Requirement | Details |
| --- | --- |
| Platform | Linux on x86-64 with AVX-512 F, BW, DQ, VL, and CD. Intel Xeon Skylake-SP and AMD Zen 4 are examples. |
| Build tools | Python 3.9 or later, CMake 3.24 or later, and a C++20 compiler with OpenMP. Tested compiler versions include GCC 12 and 13 and Clang 18 and 23 with LLVM's OpenMP runtime. |
| SSD-backed search | A kernel that permits `io_uring` and a filesystem that supports direct I/O. Use local NVMe drives for SSD throughput. [Multi-drive setup](concepts.md#several-drives). |

MARS builds with `-march=native`. Install it on the machine that will run it or on a machine with
the same CPU features. AMX and AVX-512 VNNI are optional and used when available.

Run these commands from a MARS source checkout.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The distribution is named `mars-retrieval` and is imported as `mars`.
[Build troubleshooting](faq.md#installation).

## Prepare embeddings

Use the same late-interaction model and preprocessing for documents and queries. The examples use
128-dimensional token embeddings and 32-token queries, as ColBERTv2 produces. MARS builds and
searches embeddings of up to 128 dimensions with its defaults (64 and 96 included), and larger
ones when you give the document order. Queries have 16, 32 or 64 token embeddings.

| File | Shape and contents |
| --- | --- |
| `emb.npy` | `(total_tokens, 128)`. A C-order NumPy array of little-endian `float16` or `float32` embeddings. Store all tokens for document 0 first, followed by all tokens for document 1, and so on. |
| `doclens.npy` | `(num_documents,)`. One positive integer per passage counting the embedding rows its encoder produced. The counts must sum to the number of rows in `emb.npy`. |
| `queries.npy` | `(num_queries, 32, 128)`. 16, 32 or 64 token embeddings per query (32 here), with the same embedding dimension as the corpus. Rows of zeros are padding: they add nothing to any score and MARS skips them. MARS converts queries to `float32`. |

If your encoder gives you one array per document, concatenate the arrays in corpus order and save
their row counts in the same order. Keep the mapping from each zero-based row in `doclens.npy` to
your application's document ID.

## Build and search

This first search keeps the whole index in memory. Use a corpus that fits in your available DRAM.

```python
import os

import mars
import numpy as np

index_dir = "path_to_index_dir"
input_dir = "path_to_input_dir"
emb_path = os.path.join(input_dir, "emb.npy")
doclens_path = os.path.join(input_dir, "doclens.npy")
queries_path = os.path.join(input_dir, "queries.npy")
```

Build the index once. Both inputs also accept NumPy arrays.

```python
mars.build(emb_path, doclens_path, out=index_dir)
```

To search in a later session, rerun the imports and path setup above, then open the saved index.

```python
index = mars.Index(index_dir, placement="all_dram")
queries = np.load(queries_path).astype(np.float32, copy=False)
k = 10
ids = index.search_ids(queries[:1], k=k)
print(ids[0])
```

Search returns document IDs in an array of shape
`(num_searched_queries, k)`, with the highest-scoring result first in each row. To include the
matching text, see [Passage text](python.md#passage-text).

For a larger index, check `mars.estimate_memory(index_dir).resident("all_dram")` before opening it.
Choose an SSD-backed placement if the index exceeds your memory budget.
[Index placement](concepts.md#index-placement) · [Memory estimates](python.md#module-functions).

## Tune and measure recall

Use representative queries to tune search, then measure recall on queries held back from tuning.
Both sets need ground truth, which is the exact top `k` document IDs for each query by MaxSim.
[How MaxSim works](concepts.md#multi-vector-retrieval-and-maxsim).

### Compute exact results

For a small corpus, compute exact results directly from the embeddings in `emb.npy`. For a large
corpus, score blocks of whole documents and keep the best `k` across blocks.

```python
def exact_top_k(queries, embeddings, lengths, k):
    starts = np.r_[0, np.cumsum(lengths, dtype=np.int64)[:-1]]
    ids = np.empty((len(queries), k), dtype=np.int64)

    for i, query in enumerate(queries):
        similarities = query @ embeddings.T
        maxsim = np.maximum.reduceat(similarities, starts, axis=1).sum(axis=0)
        ids[i] = np.argsort(-maxsim, kind="stable")[:k]

    return ids
```

### Tune and evaluate

Tune with the placement, worker thread count, and lane count you plan to search with. Continue
in the same Python session with at least two queries and `k` documents to try the example. For
workload tuning, use a few hundred to a few thousand representative training queries.

```python
embeddings = np.load(emb_path).astype(np.float32, copy=False)
document_lengths = np.load(doclens_path)
ground_truth = exact_top_k(queries, embeddings, document_lengths, k)
order = np.random.default_rng(7).permutation(len(queries))
split = len(order) // 2
train, held_out = order[:split], order[split:]

target = 0.95
tuned = index.tune(queries[train], ground_truth[train], k=k, targets=(target,))
if tuned.settings[0].reachable:
    ids = index.search_ids(queries[held_out], k=k, target_recall=target)
    print(f"Held-out Recall@{k}: {mars.recall(ids, ground_truth[held_out]):.3f}")
else:
    print(f"Target {target:.0%} was unreachable on the training queries.")
```

MARS saves `tuning.json` inside `index_dir` by placement, `k`, and query length. A reachable target
means a setting met the recall requirement on the tuning queries. Use the held-out recall to
check how well it performs on unseen queries. [Recall tuning](concepts.md#recall-and-search-settings) ·
[Python tuning options](python.md#indextune).
