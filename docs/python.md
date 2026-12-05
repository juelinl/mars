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

## Index.search

```text
Index.search(queries, k=100, *, target_recall=None, n_probe=96, k_doc=1800,
             c_shortlist=0.975) -> tuple[numpy.ndarray, numpy.ndarray]
```

- **Queries.** Pass an array of shape `(n, 32, dim)` or `(32, dim)` for a single query. The input
  must be convertible to `float32`.
- **Default search.** Omit `target_recall` to use `n_probe`, `k_doc`, and `c_shortlist`. The shortlist
  confidence is in the open interval `(0.5, 1)`. [Search settings](concepts.md#multi-vector-retrieval-and-maxsim).
- **Tuned search.** Set `target_recall` to use the fastest available setting that was tuned for
  at least that recall target, with your placement and `k`.

Returns `(scores, ids)` in ranking order. Both arrays have shape `(n, k)`, including for a single
query. Scores are approximate MaxSim values of type `float32`. IDs are `int64` and refer to zero-based
positions in the input corpus. Missing results are padded with `-inf` and `-1`.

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
| `mars.build(embeddings, document_lengths, out, *, threads=0, shard_roots=(), config=None)` | Build a new index directory from an embeddings file and document lengths. Pass lengths as an array of positive counts or a `doclens.bin` path. Pass two or more drive directories via `shard_roots` to stripe the index. |
| `mars.build_configuration(embeddings, document_lengths, *, threads=0, config=None)` | Return the effective build configuration as a dict, including partition sizing and any overrides in `config`. |
| `mars.describe_index(path)` | Inspect the manifest for corpus dimensions, files, and served layouts without loading the index for search. |
| `mars.verify_index(path, require_hashes=False)` | Recompute recorded file checksums. Set `require_hashes=True` to require a checksum for each file. |
| `mars.estimate_memory(path)` | Estimate resident index bytes from the manifest. Call `.resident(placement)` to sum the parts for a placement. |
| `mars.recall(ids, ground_truth, k=None)` | Compare the first `k` results to the exact top `k` IDs. The default is the width of `ids`. |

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
