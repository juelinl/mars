# Baseline: WARP (on its own XTR encoder and index)

WARP (*WARP: An Efficient Engine for Multi-Vector Retrieval*, Scheerer et al., SIGIR 2025) is a retrieval engine for
XTR. It keeps PLAID's index structure (k-means centroids plus compressed residuals per token) and changes the search:
WARP_SELECT picks the `nprobe` closest centroids of every query token and, for documents those clusters do not contain,
imputes the token's missing similarity from the centroid score at which the clusters, in order of score, add up to
`t'` embeddings; residuals are decompressed while they are scored; and a two-stage reduction merges the token scores
into document scores. The MARS paper's Table 5 (throughput
and relevance) has a WARP-XTR column: WARP in its own setting, on the embeddings of its own encoder
(`google/xtr-base-en`) and an index built by its own indexer. Commands: [REPRODUCE.md](REPRODUCE.md).

## Why XTR, and why relevance

WARP was designed for XTR, and its paper's main results use it. On the ColBERTv2 embeddings every other system here
reads (a WARP index converted from PLAID's 4-bit index), WARP was slow at the recall the other tables use: with the same harness in the fastest of the concurrency modes tried (96 x 1, 48 x 1, 8 x 8 or 4 x 16 workers x
threads), LoTTE reached 10.8 QPS at Recall@100 0.915 and MS MARCO 4.8 QPS at 0.908, and HotpotQA did not exceed 0.866
in its plan. So the paper compares WARP where it is strongest. Its XTR embeddings rank
differently from ColBERTv2's, so recall against ColBERTv2's exact top-100 does not apply: Table 5 compares relevance
against the corpora's human labels instead (Success@5 LoTTE, nDCG@10 HotpotQA, MRR@10 MS MARCO), the same labels for
every system. XTR encoded the same text collections in the same document order, so XTR and ColBERTv2 document ids
are the same and the labels apply unchanged (the label files of both are byte-identical).

| Corpus | Setting (`nprobe`, `t'`, bound) | Paper QPS (median of 3) | Paper relevance |
|---|---|---|---|
| LoTTE | `n32-t100k-b256` (32, 100,000, 256) | 193.4 | Success@5 0.6704 |
| HotpotQA | `n16-t100k-b256` (16, 100,000, 256) | 288.3 | nDCG@10 0.6142 |
| MS MARCO | `n32-t200k-b512` (32, 200,000, 512) | 245.0 | MRR@10 0.3670 |

All three: `W96-T1` (96 worker processes of one thread, sharing one loaded index), on the CPU, every evaluation
query, k = 100, three repeats on the paper's machine (AWS i7i.metal-24xl), relevance scored offline from the
returned documents. The paper ran the same eight settings on each corpus (`nprobe` 16-512, `t'` 100k-800k, bound
256-2048); the three settings above are from that run (`script/plans/table5.tsv`
holds them).

## Upstream

| | |
|---|---|
| Repository | https://github.com/jlscheerer/xtr-warp |
| Commit | `cca97613e6f969ac89f259946b976f8c5a6f1399` (2025-05-03, `main`) |
| License | MIT (`upstream/LICENSE`; its copyright line is ColBERT's, which WARP builds on) |
| Location | `upstream/`: every file of that commit, unmodified (no patches) |
| Encoder | `google/xtr-base-en` on Hugging Face (Apache-2.0), downloaded by `py/xtr_encode.py` when encoding |

## What is stored

- **XTR embeddings** (`$DATA/<d>/xtr/emb.bin`, `doclens.bin`; built from scratch only, not in the store): every
  document of the corpus's text collection encoded as upstream's `XTRCheckpoint.docFromText` does (lowercase, T5
  tokenizer truncated at 512, T5 encoder, 768 -> 128 projection, L2 normalization; one vector per token including
  `</s>`). LoTTE 511,312,126 tokens (mean 210.5 per document), HotpotQA 409,022,059 (78.2), MS MARCO 760,812,649
  (86.0); float32, 262 / 209 / 390 GB.
- **XTR queries** (`$DATA/<d>/xtr/queries.bin`): the corpus's evaluation queries (HotpotQA: the BEIR test split) in
  the same order as `raw/queries.bin`, encoded as `queryFromText` does: 32 rows each, the rows after the query's tokens
  zero (WARP masks them). Non-padding tokens per query: 11.6 / 24.4 / 9.4 on average.
- **XTR ground truth** (`$DATA/<d>/xtr/gt.tsv`): the exact float32 MaxSim top-100 of every query over the XTR
  embeddings (`py/exact_maxsim.py`), for recall; Table 5 does not use it.
- **Index** (`$DATA/<d>/warp/xtr-4bit`): upstream's indexer with its defaults: 262,144 centroids (2^floor(log2(16
  sqrt(N)))), spherical faiss k-means (4 iterations) on a document sample, 4-bit residuals, then upstream's
  `convert_index` into WARP's compacted layout. The store holds the files search uses (68 / 54 / 101 GB):
  `centroids.npy`, `bucket_weights.npy`, `bucket_cutoffs.npy`, `sizes.compacted.pt`, `codes.compacted.pt`,
  `residuals.compacted.pt`, `residuals.repacked.compacted.pt` and `warp_mvr.json` (the residual bit width). A build
  from scratch also leaves the indexer's chunk files (96 / 78 / 143 GB in all).

## Adapter (`py/warp_mvr.py`)

WARP normally encodes text itself. The adapter changes only how embeddings enter, in the script (no upstream file is
edited):

- **index**: a `PrecomputedEncoder` replaces the indexer's collection encoder and returns the documents' rows of
  `emb.bin` (the checkpoint is never loaded); the collection is the document ids, so passage ids equal document ids.
  Upstream's `convert_index` runs unmodified except its last step: it repacks the compacted residuals with
  whole-tensor int64 temporaries (about 12x the residuals; upstream's step was killed at 240 GB on LoTTE), which the
  adapter applies as the same byte-to-byte table in chunks, checked against upstream's expression on a sample; the
  output file is identical (`torch.equal` against upstream's on a 266M-token index). The index goes to
  `INDEX_ROOT/NAME` (the run context carries `index_root`, as in `baseline/plaid`'s adapter).
- **search**: the query embeddings go straight to the engine's scorer, chosen as upstream's `Searcher` does
  (`IndexScorerWARP` with one thread, `ParallelIndexScorerWARP` with fused decompression and merge with more). A plan
  row sets the scorer's `nprobe`, `t'` and bound.
- **convert**: WARP on ColBERTv2 (a 4-bit PLAID index converted to WARP's layout), the route of the ColBERTv2
  numbers above; not used by any table, and `index.sh` does not build it.

`py/xtr_encode.py` restates upstream's XTR encoding (`upstream/warp/modeling/xtr.py`) so it runs on a CUDA GPU without
WARP's package: batches are padded to their longest document instead of 512, which T5's attention mask leaves without
effect; its `check` re-encodes 68 documents WARP's way (padded to 512) and compares (on all three corpora: token counts
equal, minimum cosine 1.000000).

## How search runs

`search.sh DATASET W<workers>-T<threads> PLAN` runs one process on the CPU (CUDA hidden) over every evaluation query.

- **One thread per worker** (`W96-T1`, Table 5): the parent loads the index once, then forks the workers, which share
  its pages copy-on-write; each serves its queries `(q mod W) = w`, one at a time.
- **More threads** (`W8-T8`, ...): each worker loads its own index and runs upstream's parallel scorer.
- **Start barrier**: before every (setting, pass) the workers wait until all have finished the previous one, so a
  setting's wall time (first start to last end) does not include the drift of earlier settings. Without it, the walls
  of later settings in a tuning sweep were 1.2-5.7x the busiest worker's busy time.
- **PLAN**: one setting per line, `NAME NPROBE T_PRIME BOUND` (`T_PRIME` 0: upstream's default for the index size),
  or the name alone when it is `n<NPROBE>-t<T_PRIME>-b<BOUND>` (`t100k` = 100,000; `tdef` = 0).
- **Output**: `{"config": ...}`, a `[WORKER]` line per worker (load time, memory), one JSON line per query (`query`,
  `config`, `pass`, `ids`, `scores`, `ms` = the query's search time), and one `[RUN] mode=warp config=NAME ... qps=`
  line per setting.

## Files

| Path | What |
|---|---|
| `setup.sh` | the measured search environment (`warp`) and WARP's C++ extensions built for this CPU |
| `index.sh` | the XTR inputs and WARP's index: from scratch (one NVIDIA GPU) or, with `--download`, the paper's |
| `search.sh` | one search process over a plan of settings |
| `py/warp_mvr.py` | `index`, `repack`, `search`, `convert` over the artifact's files |
| `py/xtr_encode.py` | XTR encoding: `docs` (a shard of the collection), `merge`, `queries`, `check` |
| `py/exact_maxsim.py` | the exact MaxSim top-100 on one GPU (how `xtr/gt.tsv` was made) |
| `env/requirements-warp.txt` | pip packages of WARP's environments |
| `env/requirements-xtr.txt` | pip packages of the XTR encoding environment |
| `upstream/` | WARP at the commit above |
