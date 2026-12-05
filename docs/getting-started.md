# Getting started

## Install

MARS needs Linux, an x86-64 CPU with AVX-512 (Intel Skylake-SP or later, AMD Zen 4 or later), Python 3.9 or later,
CMake 3.24 or later and a C++20 compiler with OpenMP. AMX (Intel Sapphire Rapids and later) gives the fastest kernels.

```bash
pip install .            # from the MARS source folder
```

The package is compiled for the CPU it is installed on, so install it on the machine (or the kind of machine) that will
run it. It takes a few minutes.

## Your data

MARS works with embeddings; encode documents and queries with the same ColBERT-style model. It needs:

- the documents' token embeddings, every document's tokens in document order, as one `.npy` array of shape
  (tokens, dim) in float16 or float32, and each document's token count;
- queries as an array of shape (n, 32, dim): every query has exactly 32 token embeddings (ColBERTv2's query length);
- for tuning, a few hundred to a few thousand training queries and their exact top-k documents (below).

For example, with [PyLate](https://github.com/lightonai/pylate) and ColBERTv2:

```python
import numpy as np
from pylate import models

model = models.ColBERT(model_name_or_path="colbert-ir/colbertv2.0")
docs = [np.asarray(e, dtype=np.float16) for e in model.encode(texts, is_query=False)]
np.save("emb.npy", np.concatenate(docs))
document_lengths = [len(d) for d in docs]
queries = np.stack([np.asarray(e, dtype=np.float32) for e in model.encode(questions, is_query=True)])
assert queries.shape[1] == 32
```

## Build, tune, search

```python
import mars

mars.build("emb.npy", document_lengths, "index")               # the paper's configuration
index = mars.Index("index")                                    # the hybrid placement
index.tune(train_queries, train_ground_truth)                  # once per placement; kept in the index
scores, ids = index.search(queries, k=100, target_recall=0.95)
print(mars.recall(ids, ground_truth))                          # if you have the exact top documents
```

- `build` has nothing to choose for a first index. On the paper's 48-core server it took 3 minutes for LoTTE (2.4
  million documents) and just under two hours for MS MARCO v2 (7.9 billion tokens), at a peak DRAM of about a third of
  the index size; `threads` and `shard_roots` (one folder per drive) are its main options.
- `Index` opens the index with the filtering parts in DRAM and the residuals on SSD. [Concepts](concepts.md) explains
  the placements; `mars.estimate_memory("index").resident("hybrid")` gives the DRAM each needs.
- `tune` finds, for each recall target from 0.90 to 0.99, the fastest setting in this placement and stores it with the
  index, so `search` can take `target_recall`. Tune with the placement, threads and lanes you will serve with.
- `search` returns arrays of shape (n, k), best first: float32 MaxSim scores and int64 document ids (each document's
  position in the input).

## Ground truth for tuning

Tuning needs each training query's exact top k by MaxSim. On a small corpus NumPy computes it directly; on a large one
compute it the same way in chunks of documents, or on a GPU:

```python
def exact_top_k(queries, embeddings, document_lengths, k=100):
    starts = np.concatenate([[0], np.cumsum(document_lengths)[:-1]])
    scores = np.stack([np.maximum.reduceat(q @ embeddings.T, starts, axis=1).sum(axis=0) for q in queries])
    return np.argsort(-scores, axis=1)[:, :k]
```

Draw the training queries at random from the kind you will serve: query sets are often ordered by topic, so their first
queries are a poor sample. Check recall on other queries than the ones you tuned on.

## Next

- [Python API](python.md): every function and option.
- [C++ library](cpp.md): the same API in C++.
- [Command-line tools](command-line.md): build, tune and benchmark without writing code.
