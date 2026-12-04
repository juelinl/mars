# Baseline: IGP (incremental graph probing, CPU)

IGP (*IGP: Efficient Multi-Vector Retrieval via Proximity Graph Index*) quantizes every token embedding to its nearest
centroid plus a scalar-quantized residual, and answers a query by probing the centroids through an HNSW graph over
them, incrementally, then refining the candidate documents with the residual codes. The paper compares with its CPU
search on eight-bit residual indexes. This folder holds our patches to upstream, the index builder, the search driver
and the three entry points; [REPRODUCE.md](REPRODUCE.md) gives the commands.

| File | What |
|---|---|
| `setup.sh` | upstream at the pinned commit with `patches/`, the measured search environment, the IGP module for this CPU |
| `index.sh DATASET [--download] [--bits 4]` | the eight-bit index: built from scratch (one NVIDIA GPU), or the paper's from the data store; `--bits 4`: the four-bit index, which only Figure 4 uses |
| `search.sh DATASET <8bit\|4bit>/T<threads> PLAN` | one search process over a plan of settings |
| `py/build_index.py` | upstream's index build over our embedding files |
| `py/build_sq_from_vq.py` | an index with another residual bit width from an existing index's centroids (MS MARCO 8-bit) |
| `py/igp_mvr.py` | the search driver |

## Upstream

| | |
|---|---|
| Repository | https://github.com/DBGroup-SUSTech/multi-vector-retrieval |
| Commit | `68735eb78068a9c4d51a44ae53f885a81500249f` (2026-04-19) |
| License | none. This repository does not include the code: `setup.sh` fetches it at the commit into `upstream/` (not tracked) and applies `patches/*.diff` in order |

## Changes to upstream

`setup.sh` applies them in this order.

1. **`01-integration.diff`: the upstream state that built the paper's indexes.** The quantizer is unchanged.
   - Data: the new `script/data/dataset_io.py` reads our binary files `<GPU_MVR_DATASET_ROOT>/<d>/raw/{data.bin,
     doclens.bin}` (float32 tokens in document order, int32 tokens per document) in chunks of 262,144 tokens
     (`IGP_BINARY_MAX_TOKENS_PER_CHUNK`), where upstream read ColBERT's chunk files from a fixed per-user directory.
     `vq.py`, `vq_sq_pack.py`, `eval_igp.py` and `util.py` use it; indexes go to `<IGP_LOCAL_DATA_ROOT>/Index/<d>/`.
   - Centroids: `util.paper_n_centroid` = int(16 sqrt(tokens)); upstream's `eval_igp.py` configuration rounds
     16 sqrt(tokens) down to a power of two.
   - Memory: `vq_sq_pack.vq_sq_ivf` frees the k-means sample before the pass over all tokens.
   - Build: CMake takes Eigen, spdlog, pybind11, TBB and the CUDA toolkit from the conda environment instead of fixed
     paths; `USE_CUDA` is an option; `-march=native` is the cache variable `IGP_CPU_ARCH_FLAGS`; `CPPIOUtil.hpp` has
     no fixed home path. Files of upstream's GPU variant also changed (not used here).
   - Search: the HNSW graph over the centroids uses M = 64 (upstream 32; efConstruction 200 unchanged).
2. **`02-search-state.diff`: the search state is kept across calls.** `IGP::search()` built one `IGPAlg` per thread
   on every call, each building an HNSW graph over all centroids (about 4 minutes for LoTTE's 261,052 centroids with
   8 threads), so every timed call included index construction. The per-thread state is now built on the first call
   with a given thread count and reused; `IGPAlg::reset()` already clears the per-query state, so results are
   unchanged.
3. **`03-probe-m.diff`: `IGP_PROBE_M`.** The environment variable sets M of the centroid graph (default 64), which
   is built when a search starts; `search.sh` sets 64.

## Index

An index is the directory `IGP-n_centroid_<C>-n_bit_8` (LoTTE C = 261,052, HotpotQA 269,212, MS MARCO 390,887), or
`-n_bit_4` for the four-bit index (the same files with four-bit residual codes; 17 / 18 / 38 GB):

| File | Content |
|---|---|
| `centroid_l.npy` | float32 [C, 128], L2-normalized k-means centroids |
| `vq_code_l.npy` | uint32 [N], the centroid of every token |
| `weight_l.npy` | float32 [2^bits], the residual quantization values |
| `residual_code_l.npy` | uint8 [N x 128 x bits / 8], packed residual codes, first value in the high bits |
| `constructor_insert_item.json` | tokens per document, documents, dimension, C, bits |

**Build (upstream's pipeline,** `eval_igp.approximate_solution_build_index` -> `vq_sq_pack.vq_sq_ivf`, run by
`py/build_index.py`): sample min(n, 1 + int(8 sqrt(120 n))) of the n documents (`random.seed(12345)`); faiss k-means
on the GPU over the sample's tokens with C = int(16 sqrt(N)) for N tokens, 20 iterations, seed 123, then L2-normalize
the centroids; `IGP.compute_quantized_scalar` on the sample gives the residual cutoffs and weights; then for every
262,144-token chunk, each token's nearest centroid (inner product, torch on the GPU) and its residual code
(`CompressResidualCode`). The residual codes of the whole corpus are held in memory until they are saved. The
centroid HNSW graph is not stored: the search builds it.

- **LoTTE, HotpotQA:** `py/build_index.py --n-bit 8`.
- **MS MARCO:** the direct eight-bit build was killed at the paper's 120 GB memory limit. The centroids and centroid
  ids do not depend on the bit width, so the eight-bit index was made from the four-bit index (`py/build_index.py
  --n-bit 4`) with upstream's own functions by `py/build_sq_from_vq.py`. `codes` (GPU) takes upstream's k-means
  sample, assigns it to the four-bit centroids and checks those codes and five embedding chunks against the four-bit
  index's centroid ids (no mismatch among the 17,598,370 sample tokens or in the 5 checked chunks of 2,278). `sq`
  (CPU) computes the cutoffs and weights from that sample and every token's eight-bit residual code, in parallel over
  token ranges, and copies `centroid_l.npy` and `vq_code_l.npy`.
- **Checks:** LoTTE's eight-bit index made the MS MARCO way from LoTTE's four-bit index is byte-identical to the
  LoTTE eight-bit index of the full pipeline (all five files). The separate four- and eight-bit builds of LoTTE, and
  of HotpotQA, ran on two V100 nodes and gave identical `centroid_l.npy` and `vq_code_l.npy`: the build is
  reproducible on that GPU type. Other GPUs: not checked on the corpora. With `index.sh` on an RTX 3090, a small
  synthetic corpus gave the same five files by both paths (four-bit plus `build_sq_from_vq.py`, and direct eight-bit)
  and on a second build.

**Build environment** (`index.sh` creates it as `$ROOT/envs/igp-build`): the package set and versions of the
environment that built the paper's indexes: conda-forge `python 3.11.15`, `cxx-compiler 1.11.0` with `gxx 14.3.0`,
`cmake 4.3.4`, `ninja 1.13.2`, `make 4.4.1`, `pybind11 3.0.3`, `spdlog 1.17.0`, `tbb`/`tbb-devel 2023.0.0`,
`openblas 0.3.33`, `eigen 5.0.1`, `zlib 1.3.2`, `numpy 2.4.6`, `pandas 3.0.3`, `scipy 1.17.1`, `tqdm 4.68.3`; pip
`torch 2.6.0+cu126` (download.pytorch.org/whl/cu126) and `faiss-gpu-cu12 1.14.1.post1`. The IGP module is built in it
with `-DUSE_CUDA=OFF`: the module (`src/app/IGP.cpp`) contains no CUDA code. That environment also had `libcuvs 26.04`
and `cuda-version 12.9` and compiled with `USE_CUDA=ON`, which only upstream's GPU-variant targets use; they are left
out. MS MARCO's `codes` step ran with torch 2.14.0+cu126 on an A100 and `sq` in the search environment; `index.sh`
runs both in the build environment (the codes check above guards the first, and the LoTTE check shows that the
quantizer's output did not depend on the machine).

## Search

`search.sh DATASET 8bit/T<threads> PLAN` runs `py/igp_mvr.py search` over all evaluation queries of the corpus, with
`IGP_PROBE_M=64`, `<threads>` OpenMP threads and the index read into memory. A plan row is `NAME NPROBE PROBE_TOPK`:
the centroids probed by the incremental graph search, and the candidate documents refined with the residual codes
(at least k = 100). The driver loads the four arrays, makes one untimed call on the first `<threads>` queries that
builds the per-thread search state (`<threads>` HNSW graphs over the C centroids), then for each plan row makes one
`search()` call over all queries: IGP runs one query per thread, qps = queries / wall time of the call, and each
query's `ms` is IGP's own time for it under that concurrency. Output, in order: `{"config": ...}`, `[LOAD]` (load and
search-state seconds, peak RSS), one JSON line per query (`query`, `config`, `pass`, `ids`, `scores`, `ms`), a
`[RUN] ... qps=` line per setting, `[DONE]`. Upstream also prints spdlog lines.

**Search environment** (`setup.sh` unpacks it from the data store as `$ROOT/envs/igp`, exactly as measured): created as

```bash
conda create -n igp -c conda-forge python=3.11 cxx-compiler cmake ninja make pybind11 spdlog tbb tbb-devel \
    openblas eigen zlib numpy pandas scipy tqdm pip
```

(Python 3.11, numpy 2.4.6, pybind11 3.1.0). `setup.sh` builds the IGP module with `-DUSE_CUDA=OFF` and
`-march=native` into `$ROOT/build/igp`: build it on the machine that runs the searches.
