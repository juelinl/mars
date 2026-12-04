# Baseline: LEMUR (learned single-vector proxy + exact MaxSim reranking)

LEMUR reduces multi-vector search to single-vector search: a small MLP maps query tokens to features, each document
gets one learned proxy vector, an ANN index over the proxies proposes k' candidates, and exact MaxSim over the
candidates' token embeddings ranks them. The MARS paper runs it in the LEMUR paper's own setup, which we call
`cq-glass-r64-l800`: training tokens from corpus passages encoded with the ColBERTv2 query encoder, the paper's
hyperparameters, and Glass HNSW (R = 64, L = 800, SQ8U) over the proxies. Commands: [REPRODUCE.md](REPRODUCE.md).

## Upstream

| | |
|---|---|
| Repository | https://github.com/ejaasaari/lemur ("LEMUR: Learned Multi-Vector Retrieval", ICML '26, arXiv 2601.21853) |
| Commit | `e892aebc574f05a7013e3dc3a5b90ed2c9b9642f` (2026-09-13) |
| License | MIT (`upstream/LICENSE`) |
| Location | `upstream/`: every file of that commit, unmodified |
| ANN library | https://github.com/zilliztech/pyglass at `d2296ec447d2374ee8f88c6d3b85be1b1e434ad3`, fetched by `setup.sh`, with one local fix (below) |

## What is trained and stored

- **Model** (`upstream/lemur/lemur.py`, `model.py`): an MLP phi(x) = W'' psi(x) from one query token x (128-d) to
  standardized single-token MaxSim scores against m' = 8,192 sampled corpus documents. psi = Linear(128 -> 2048) +
  LayerNorm + GELU, so the proxy dimension is d' = 2048. It is trained on n = 100,000 tokens sampled from the training
  set for 100 epochs (Adam 3e-3, batch 512, gradient clip 0.5, MSE): upstream `fit()`'s defaults, which are the LEMUR
  paper's. On the GPU upstream trains with mixed precision.
- **Training set** (LEMUR paper Sec. 4.3): 4,000 passages sampled from the corpus's text collection and encoded with
  the ColBERTv2 *query* encoder (32 tokens each, as queries), 128,000 tokens, made by `py/colbert_encode.py`. It is
  a dataset input: `index.sh` fetches it. It uses no queries, so it overlaps no evaluation set.
- **Document proxy** w_j (one per document, 2,048 float32 = 8,192 B): the least-squares fit of <w_j, psi(x)> to
  document j's single-token MaxSim scores over n' = 16,384 sampled training tokens (upstream `compute_weights`).
- **Query proxy**: the mean of psi over the query's 32 tokens (upstream `compute_features`); <w_j, Psi(X)> estimates
  MaxSim(X, D_j) up to a fixed affine map (the training targets are standardized).
- **Stored** in `$DATA/<d>/lemur/cq-glass-r64-l800/`: `mlp.pt` (68 MB, upstream's `save_mlp`), `W.npy` (all
  proxies, 19.9 / 42.9 / 72.4 GB for LoTTE / HotpotQA / MS MARCO), `glass-r64-l800.glass` (the HNSW graph only, 264
  B/document) and `.json`, `meta.json` (sizes, timings, training details). Glass cannot save its searcher, so search
  rebuilds it from `W.npy` at every load: `W.npy` must be kept.

`py/lemur_mvr.py` calls only upstream's public classes plus two internal steps of `Lemur.fit`: `train` sets what
`fit` sets and calls `_train_mlp` with `fit`'s defaults, then computes the proxies with `compute_weights` in chunks of
262,144 documents written to a memory-mapped `W.npy`. Upstream's `_fit_corpus` would hold all of W on the GPU (20 GB
for LoTTE) and save a second copy. The RNG state is reset before every chunk, so every chunk draws the same
least-squares sample, as one upstream call would; on 6,000 documents chunked and single-call W are identical on the
CPU and differ by at most 5.6e-6 on CUDA.

## How search runs

`search.sh DATASET B<batch>-T<threads> PLAN` runs one process on the CPU (CUDA hidden) over every evaluation query.

- **Load**: `W.npy` is read into memory, quantized into Glass's SQ8U searcher (2,048 B/document; W is then freed),
  and `Searcher.optimize()` runs; then the float32 token embeddings `emb.bin` are read into memory (`--resident`).
  Upstream's reranker takes float32 only, so peak memory is the float32 token store (136 / 145 / 306 GB) plus the
  searcher (codes, graph, model).
- **Per batch of `<batch>` queries**: query proxies -> Glass `batch_search` for the k' best proxies at search breadth
  EF -> upstream `MaxSim.rerank_subset_fixed` over the candidates' float32 tokens -> top 100. `<threads>` is the thread
  count of all three stages; the reranker parallelizes over the queries of a batch, so `<batch>` should be at least
  `<threads>` (the paper: `B128-T96` and `B256-T96`).
- **PLAN**: one setting per line, `NAME K' EF` (blank lines and `#` lines skipped), with EF >= K' (a row without EF
  gets 0). The LEMUR paper does not state the searcher's quantizer: we use the build quantizer, SQ8U.
- **Output**: one JSON line per query (`ids`, `ms` = the wall time of its batch, per-stage times) and one
  `[RUN] mode=lemur config=NAME ... qps=` line per setting; the first line records the load times and memory.

## pyglass fix (`patches/pyglass-graph-load-int64.patch`)

pyglass's `Graph::load` computes the graph's byte count `N * K * 4` in int32, which overflows for graphs of 2 GiB or
more: MS MARCO's (8,841,823 x 64 x 4 bytes = 2.26 GB) then loads as zeros and every search returns one node and id 0.
`save` already uses int64; the patch casts the read size too (one line in `glass/graph.hpp`). This is a known open
issue, https://github.com/zilliztech/pyglass/issues/23, and d2296ec was pyglass's latest commit when we built it. The
graph files were always correct; LoTTE and HotpotQA are not affected. pyglass d2296ec also does not compile against
pybind11 3.x, so `setup.sh` builds it with pybind11 < 3.

## Files

| Path | What |
|---|---|
| `setup.sh` | the measured environment (`lemur-glass`), LEMUR's MaxSim extension and patched pyglass built for this CPU |
| `index.sh` | the index from scratch (one GPU for training) or, with `--download`, the paper's index |
| `search.sh` | one search process over a plan of settings |
| `py/lemur_mvr.py` | `train`, `ann` (Glass graph) and `search` over the artifact's raw files (document id = position in `doclens.bin`) |
| `py/colbert_encode.py` | how the training set was made (`train-set`) and the id checks (`check-docs`, `check-queries`); needs the text collections and a GPU |
| `patches/pyglass-graph-load-int64.patch` | the pyglass fix above |
| `upstream/` | LEMUR at the commit above |
