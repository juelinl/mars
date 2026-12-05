# Python API

`import mars`. Every function's docstring has the details (`help(mars.Index.search)`).

## Index

```python
index = mars.Index(path, placement="hybrid", *, threads=0, lanes=1, device="auto")
```

| Argument | Meaning |
|---|---|
| `placement` | `"hybrid"` (default), `"all_dram"`, `"all_ssd"`, or three of `ram`/`ssd` for the IVF, flat and residual parts, e.g. `"ram,ssd,ssd"` |
| `threads` | worker threads; 0 uses every CPU the process may use |
| `lanes` | queries a batch search runs at once, each on threads / lanes threads: many one-thread lanes give the highest throughput, one lane the lowest latency |
| `device` | SSD read settings: `"auto"` (detects an AWS i7i instance), `"i7i"`, `"generic"` or a profile file |

`index.info` describes the open index (documents, dimension, placement, threads, lanes, kernels, load time).

```python
scores, ids = index.search(queries, k=100, *, target_recall=None, n_probe=96, k_doc=1800, c_shortlist=0.975)
```

`queries` has shape (n, 32, dim) or (32, dim). With `target_recall`, the search uses the setting `tune` found for that
target in this placement and k; otherwise it uses the three knobs ([Concepts](concepts.md)). Returns two (n, k) arrays,
best first; a query with fewer than k results pads with score `-inf` and id `-1`.

```python
result = index.tune(queries, ground_truth, *, k=100, targets=(0.90, ..., 0.99), margin=0.005, repeats=3,
                    gamma=None, refit_gamma=False, write=True)
```

`ground_truth` has shape (n, at least k): each training query's exact top documents, best first. Returns the fitted
`gamma` and one `TunedSetting` per target (`n_probe`, `k_doc`, `c_shortlist`, the training `recall` and `qps`, and
`reachable`). With `write`, the settings are stored in the index directory for later opens.

Searches and tuning on one index run one at a time, without holding the GIL.

## Functions

| Function | What it does |
|---|---|
| `mars.build(embeddings, document_lengths, out, *, threads=0, shard_roots=(), config=None)` | builds an index from a `.npy` (or raw) embeddings file and the documents' token counts (an array or a `doclens.bin` path); `config` overrides the paper's configuration, e.g. `{"partition": {"leaves": 1048576}}` |
| `mars.build_configuration(embeddings, document_lengths, *, threads=0, config=None)` | the configuration `build` would use, as a dict |
| `mars.estimate_memory(path)` | the DRAM each part needs; `.resident("hybrid")` sums a placement (add about 400 MiB plus 40 MiB per lane) |
| `mars.describe_index(path)` | the index's shape, files and served layouts |
| `mars.verify_index(path, require_hashes=False)` | recomputes every file's hash; raises on a mismatch |
| `mars.recall(ids, ground_truth, k=None)` | Recall@k of search results |

## Errors and logging

Every error is a `mars.Error`: `InvalidArgumentError` (also a `ValueError`) for bad arguments or an untuned target,
`UnsupportedError` for a CPU without AVX-512 or an index from another version, `FileError` (also an `OSError`) for
files. MARS's messages (what a load placed in DRAM, build progress) go to the `mars` logger:
`logging.getLogger("mars").setLevel(logging.INFO)` with a handler shows them.
