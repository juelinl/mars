# Baseline: PLAID (ColBERTv2 engine)

PLAID, the search engine of ColBERTv2, run on our precomputed ColBERTv2 token embeddings. The commands that set it
up, build its indexes and run it: [REPRODUCE.md](REPRODUCE.md).

## Upstream

| | |
|---|---|
| Repository | https://github.com/stanford-futuredata/ColBERT |
| Commit | `cc4f3dc91c0b45d2d08c251d9d95178285c65f1c` (2025-10-14, `v0.2.22-2-gcc4f3dc`, package version 0.2.22) |
| Location | `upstream/`, copied without `.git`, unmodified (no patches) |
| License | MIT (`upstream/LICENSE`) |

## Environment

`setup.sh` unpacks the environment the paper's runs used (`$STORE/envs/plaid.tar.gz`, checked against its SHA-256)
to `$ROOT/envs/plaid`; the from-scratch index build uses the same environment. It was created from upstream's
`upstream/conda_env_cpu.yml` (Python 3.8, `pytorch-cpu` 1.13, `faiss-cpu`) with one deviation: the pytorch-channel
`faiss-cpu` 1.7.4 build links MKL 2021 (`libmkl_intel_lp64.so.1`) while the solver installs MKL 2022, so faiss 1.7.4
comes from conda-forge:

```bash
sed 's/^name: colbert/name: plaid/' upstream/conda_env_cpu.yml > plaid_env.yml
conda env create -f plaid_env.yml
conda install -n plaid --override-channels -c conda-forge "conda-forge::faiss-cpu=1.7.4" "conda-forge::libfaiss=1.7.4"
```

It holds torch 1.13.1, faiss 1.7.4, transformers 4.46.3 and ninja 1.13.2. The scripts import ColBERT from `upstream/`
(`PYTHONPATH`). ColBERT compiles four C++ extensions (`segmented_maxsim_cpp`, `decompress_residuals_cpp`,
`filter_pids_cpp`, `segmented_lookup_cpp`) with `torch.utils.cpp_extension` on first use; `setup.sh` compiles them
once for this CPU into `$ROOT/build/torch_ext` (host `c++`, the environment's `ninja`).

## Adapter (`py/plaid_mvr.py`)

PLAID normally encodes text itself. The adapter changes only how embeddings enter, by monkeypatching in the script
(no upstream file is edited):

- the collection is the document ids, so PLAID passage ids equal our document ids;
- `PrecomputedEncoder` replaces `CollectionEncoder`: it returns the documents' rows of the embedding file, `emb.bin`
  (float32) or `emb.f16.bin` (its float16 copy, widened to the same float32 values);
- the model checkpoint is never loaded (stub `Checkpoint` in the indexer and searcher), and the CPU
  `segmented_maxsim` extension the model constructor would load is loaded with the same upstream call;
- indexing: the number of centroids is 2^floor(log2(16 sqrt(N))) for the exact token count N, as in the paper's
  indexes; upstream computes the same formula from an estimate of N taken from its k-means sample (for LoTTE the step
  from 131,072 to 262,144 centroids is only 0.8% above the true N);
- queries are our 32 x 128 embeddings, passed to `Searcher.dense_search` (no query encoder; search-only timing).

Sampling, k-means, residual compression, the IVF and every search stage are upstream's. The index is built with one
rank, in-process (`avoid_fork_if_possible`), on CPU (`CUDA_VISIBLE_DEVICES=""`), into `INDEX_ROOT/NAME` (the run
context carries `index_root` too: upstream's launcher merges the context's configuration over the indexer's).

## Indexes

Two per corpus, `4bit` and `8bit` (residual bits per dimension); EMVB's index reuses the coarse partition of `8bit`.
Every parameter except `nbits` is a ColBERTConfig default:

| | LoTTE | HotpotQA | MS MARCO |
|---|---|---|---|
| documents M / tokens N | 2,428,854 / 266,205,513 | 5,233,329 / 283,106,718 | 8,841,823 / 596,847,412 |
| centroids, 2^floor(log2(16 sqrt(N))) | 131,072 | 262,144 | 262,144 |
| k-means sample: tokens of 1 + int(16 sqrt(120 M)) random documents | 273,157 documents | 400,959 | 521,173 |
| chunks of 25,000 documents | 98 | 210 | 354 |
| index size, 4-bit / 8-bit | 18 / 34 GiB | 19 / 36 GiB | 40 / 75 GiB |

K-means: faiss `Kmeans`, 4 iterations, seed 123, on the sample less a 5% held-out set (at most 50,000 tokens); the
centroids are L2-normalized and the held-out residuals give the bucket cutoffs and weights. Each index runs its own
k-means. Bytes per token: a 4-byte centroid id plus 128 nbits / 8 residual bytes (68 or 132). Index directory:
`metadata.json`, `plan.json`, `centroids.pt`, `buckets.pt`, `avg_residual.pt`, `ivf.pid.pt`, and per chunk c
`c.codes.pt`, `c.residuals.pt`, `c.metadata.json`, `doclens.c.json`.

**The paper's indexes** (`index.sh --download`) were built with the parameters above by an earlier project's indexer
for precomputed embeddings (`EmbeddingIndexer`, a fork of ColBERT 0.2.22's indexer with the same sampling, k-means,
compression and IVF code), on one V100 GPU with 32 CPU cores: k-means (faiss 1.7.2 GPU) and the token assignment in
float16, the document sample unseeded. Build time 16-27 min per index for LoTTE and HotpotQA, 50-52 min for MS MARCO;
peak RSS 119-153 GiB. Their `plan.json` and `metadata.json` record the parameters above (`num_embeddings_est` = N).

**From scratch** (`index.sh`, CPU only) runs upstream's indexer through the adapter with the same parameters. It
differs from the paper's build in numerics only: faiss-cpu 1.7.4 k-means and float32 assignment on the CPU, and
upstream's seeded sample (12345). The result is an equivalent index, not the same centroids. Being seeded, the 4-bit
and 8-bit indexes came out with the same centroids, token assignment and IVF on a LoTTE subset (the paper's two
differ). Its time and memory at full scale have not been measured.

`--mmap` (upstream `load_index_with_mmap`) needs a single-chunk index; upstream's
`python -m colbert.utils.coalesce --input DIR --output DIR-coalesced` concatenates the chunks. The paper's runs do
not use it.

## Search (`search.sh`)

`search.sh DATASET <4bit|8bit>/T<threads>-W<workers> PLAN` loads the index once, then forks `<workers>` processes
that share it copy-on-write (`--share`), each with `<threads>` torch threads, and deals the evaluation queries to them
round-robin, closed loop. PLAN rows are `ID NCELLS CENTROID_SCORE_THRESHOLD NDOCS`, upstream's `ncells`,
`centroid_score_threshold` and `ndocs` (its k = 100 defaults: 2, 0.45, 1024); k = 100. The output has one JSON row
per query (`ids`, `scores`, `ms` = the `dense_search` call's wall time) and one `[RUN] ... qps=` line per setting,
where wall time runs from the first worker's start to the last worker's end. Workers wait at a start barrier until
every worker is forked and loaded, so all of them begin timing together (without it, workers forked one at a time
from the loaded index started seconds apart and that lag counted as search time).

## Checks

- Adapter against exact search: a 50,000-document LoTTE subset (5.24M tokens), 2-bit index built by the adapter,
  50 queries against an exact float32 MaxSim brute force over the subset: overlap@10 / @100 0.884 / 0.778 at the
  k = 100 default (2, 0.45, 1024), 0.892 / 0.868 at (4, 0.4, 4096).
- `--share`: on LoTTE 8-bit, 320 queries x 2 settings, 16 workers x 2 threads and 32 x 1 shared return ids identical
  to 1 x 32 in all 640 rows.
- `index.sh` from scratch on the first 30,000 LoTTE documents (3,180,662 tokens, two chunks; 12 cores of a Xeon
  Silver 4214R): `plan.json` records 16,384 centroids and the exact token count; the 8-bit build took 213 s (k-means
  90 s). `search.sh` over both indexes, 50 queries against an exact float32 MaxSim top-100 over the subset: R@100
  0.945 (4-bit) and 0.975 (8-bit) at (8, 0.4, 8192).
