# Python API

Import the package with `import mars`. To install MARS and build your first index, see the
[Python walkthrough](getting-started.md).

## Opening an index

```python
index = mars.Index(path, placement="hybrid", threads=0, lanes=1, device="auto")
```

| Argument | Behavior |
| --- | --- |
| `path` | Directory written by `mars.build` or `mars_build`. |
| `placement` | `"hybrid"`, `"all_dram"`, `"all_ssd"`, or a comma-separated triplet of `ram` and `ssd` in IVF, flat, residual order. |
| `threads` | Number of worker threads. `0` uses every CPU available to the process. |
| `lanes` | Number of concurrent queries in a batch. At least one worker thread is required per lane. |
| `device` | SSD read profile. Use `"auto"`, `"i7i"`, `"generic"`, or the path to a profile file. Automatic selection uses the i7i profile on AWS i7i instances and the generic profile elsewhere. |

`index.info` returns an `IndexInfo` with the corpus size, embedding dimension, placement, worker
and lane counts, selected kernels, and load time.

## Search for document IDs

```text
Index.search_ids(queries, k=100, *, target_recall=None, n_probe=96, k_doc=1800,
                 c_shortlist=0.975) -> numpy.ndarray
```

Pass an array of shape `(n, t, dim)` or `(t, dim)` for a single query, where `t`,
the number of token embeddings per query, is 16, 32 or 64 (`mars.QUERY_TOKENS`). The input must be
convertible to `float32`.

Returns an `int64` array of shape `(n, k)`, including for a single query. IDs are zero-based
positions in the input corpus, ordered by rank. Missing results are padded with `-1`.

### Search settings

`search_ids()`, `search()`, and `search_passages()` accept the same search parameters.
Set them on individual calls using the same open index.

| Parameter | Default | What it controls |
| --- | --- | --- |
| `n_probe` | `96` | IVF lists to probe per query token. |
| `k_doc` | `1800` | Maximum number of candidate documents to keep for refinement. |
| `c_shortlist` | `0.975` | Confidence threshold for retaining candidates for reranking. Must be greater than 0.5 and less than 1. |
| `k` | `100` | Number of results to return per query. |

This call probes 32 lists per query token, refines up to 600 candidates, and returns 10 results.

```python
ids = index.search_ids(queries, k=10, n_probe=32, k_doc=600)
```

If you have representative queries and their exact top-10 document IDs, you can tune once for
a recall target. By default MARS saves the settings in `tuning.json` for later sessions.

```python
result = index.tune(train_queries, exact_top10_ids, k=10, targets=(0.95,))
if result.settings[0].reachable:
    ids = index.search_ids(queries, k=10, target_recall=0.95)
```

With `target_recall`, MARS selects a reachable tuned setting for the index placement, query
length, and `k`. The target reflects recall on the tuning queries. Measure recall on held-out
queries to check how well the setting transfers. [Tuning walkthrough](getting-started.md#tune-and-measure-recall).

### Index.search

`Index.search()` accepts the same arguments and returns `(scores, ids)`. Scores are approximate
MaxSim values in a `float32` array of shape `(n, k)`. Missing scores are padded with `-inf`.

## Passage text

Passage text is optional. To save it during a build, pass one string per document in the
same corpus order as `document_lengths` and the grouped embedding rows. `passages` accepts
an iterable, so you can stream the text from a file.

```python
import mars

index_dir = "my_mars_index"
mars.build(embeddings, document_lengths, out=index_dir, passages=corpus_passages)

# Reopen the index in this session or a later one.
index = mars.Index(index_dir)
ids, texts = index.search_passages(queries, k=10)
```

`texts[query][rank]` contains the passage for `ids[query, rank]`. A padded ID of `-1` corresponds
to `None`. Search options such as `target_recall` work the same way as on `Index.search_ids()`.

To use text already in memory with any existing index, call
`index.search_passages(queries, k=10, passages=corpus_passages)` with a sequence in corpus order.
Otherwise, the method reads `passages.bin` in the index directory. MARS maps its offset table
and fetches the matching UTF-8 byte ranges with batched `io_uring` reads. The reader falls back
to positional reads when the kernel disallows `io_uring` for text fetching. Copy the full index
directory to keep the passages with their embeddings. MARS raises `mars.FileError` if the passage
file is missing or belongs to a different index. Existing `passages.sqlite3` files can still be read.

## Index.tune

```text
Index.tune(queries, ground_truth, *, k=100, targets=(0.90, ..., 0.99),
           margin=0.005, repeats=3, gamma=None, refit_gamma=False,
           write=True) -> TuningResult
```

Pass training queries and an integer array of shape `(n, at least k)` containing the exact top
document IDs in rank order. Ground truth can use `-1` for padding.

| Argument | Behavior |
| --- | --- |
| `k` | Result count and the cutoff for Recall@k. |
| `targets` | Recall targets in `(0, 1]`. The defaults are 0.90 through 0.99 in steps of 0.01. |
| `margin` | A setting for target `T` must reach training recall of at least `T + min(margin, (1 - T) / 10)`. |
| `repeats` | Extra measurements for close finalists. Selection uses median throughput. |
| `gamma`, `refit_gamma` | Control the adaptive shortlist's error scale. By default, reuse the fitted value if present or fit it from the training queries. Pass a positive `gamma` to use a fixed value. Setting `refit_gamma=True` forces a new fit. |
| `write` | Save tuning to `tuning.json` for later opens. With `False`, the new settings are available on the current index instance. |

`TuningResult` contains `gamma`, `gamma_fitted`, and one `TunedSetting` per distinct target in
ascending order. Each setting reports whether the target was reachable, the required and
measured training recall, the search parameters, and throughput in queries per second.

Search and tune calls on the same index are serialized. Both release the Python GIL while the
native operation runs.

## Module functions

| Function | Behavior |
| --- | --- |
| `mars.build(embeddings, document_lengths, out, *, passages=None, threads=0, shard_roots=(), config=None)` | Build a new index directory. Embeddings and document lengths each accept a NumPy array, a `.npy` path, or the corresponding [MARS binary file](command-line.md#input-files). Pass optional [passage text](#passage-text) to save it with the index. For [multi-drive striping](concepts.md#several-drives), pass one directory per drive in `shard_roots` (two or more drives). |
| `mars.build_configuration(embeddings, document_lengths, *, threads=0, config=None)` | Accept the same inputs as `mars.build` and return the effective build configuration as a dict, including partition sizing and any overrides in `config`. |
| `mars.describe_index(path)` | Inspect the manifest for corpus dimensions, files, and served layouts without loading the index for search. |
| `mars.verify_index(path, require_hashes=False)` | Recompute recorded file checksums. Set `require_hashes=True` to require a checksum for each file. |
| `mars.estimate_memory(path)` | Estimate resident index bytes from the manifest. Call `.resident(placement)` to sum the parts for a placement. |
| `mars.recall(ids, ground_truth, k=None)` | Compare the first `k` results to the exact top `k` IDs. The default is the width of `ids`. |

In-memory embeddings must be a two-dimensional `float16` or `float32` array. Group each
document's embedding rows together in corpus order. `document_lengths[i]` is the number of
embedding rows the encoder produced for passage `i`. These counts are positive integers and
must sum to the total number of embedding rows. When you change encoders, regenerate the
embeddings and counts together. You can reuse the original passage text in the same order.

For passages with 3, 5, and 2 embedding rows, pass `document_lengths=[3, 5, 2]` to
`mars.build()`. MARS computes `[0, 3, 8, 10]` internally, so the three passages occupy
`embeddings[0:3]`, `embeddings[3:8]`, and `embeddings[8:10]`.

An embeddings array is saved to a temporary `.npy` file. Pass the existing file path for large
corpora to avoid a second copy on disk.

For memory estimates, allow about 400 MiB plus 40 MiB per lane for working memory. An IVF tier
loaded into DRAM may temporarily require about twice that tier's resident size during opening.

## Errors and logging

| Exception | Typical cause |
| --- | --- |
| `mars.InvalidArgumentError` (also a `ValueError`) | Invalid shape or option, or a recall target with no usable tuning entry. |
| `mars.UnsupportedError` | Unsupported CPU or index format. |
| `mars.FileError` (also an `OSError`) | A file could not be opened, read, or written. |

These exceptions derive from `mars.Error`. Library messages go to the `mars` logger. Enable them
with `logging.basicConfig(level=logging.INFO)` or attach a handler to that logger in your application.
