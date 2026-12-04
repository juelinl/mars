# Baseline: GEM (graph index over multi-vector sets)

GEM indexes each document's set of token embeddings as one node of a proximity graph, with the distance between two
documents measured over their fine-centroid codes, and reranks its candidates with exact float32 MaxSim. Commands for
setup, index and search: [REPRODUCE.md](REPRODUCE.md).

| Path | What |
|---|---|
| `setup.sh` | fetches upstream at the pinned commit into `upstream/`, applies `patches/`, unpacks the `gem` environment, builds `gem_mvr` |
| `index.sh` | builds the index from scratch (prep on one GPU, graph on the CPU) or, with `--download`, fetches the paper's |
| `search.sh` | one search process over a plan of settings |
| `py/gem_prep.py`, `py/kmeans_cupy.py` | prep: fine codebook, codes, coarse stage |
| `adapter/gem_mvr.cpp`, `adapter/CMakeLists.txt` | the adapter `gem_mvr` (`build`, `search`), built with upstream as a subproject |
| `patches/` | our changes to upstream, one diff each |

## Upstream

| | |
|---|---|
| Repository | https://github.com/sigmod26gem/sigmod26gem ("GEM: A Native Graph-based Index for Multi-Vector Retrieval", SIGMOD 2026) |
| Commit | `ee69e35e7026240f6ed50a42c5bafa19425241b2` (2026-09-21) |
| License | none, so it is not redistributed: `setup.sh` fetches it into `upstream/` (ignored by git) and applies `patches/*.diff` in order |

## Changes to upstream (`patches/`)

| Patch | File | What and why |
|---|---|---|
| `01-parallel-insertion.diff` | `src/build/cluster_graph.cpp` | inserts a graph cluster's documents in parallel (`omp parallel for schedule(dynamic)` after the cluster's entry document), as the original GEM build did (`tests/reference/gem_example.cpp`, `build_fine_cluster`); the refactored library had made it serial, far too slow at this scale (one qEMD between two LoTTE documents costs about 2 ms, and each insertion computes hundreds). One thread keeps upstream's serial order |
| `02-label-lookup-lock.diff` | `src/graph/detail/insert_update.inl` | takes `label_lookup_lock` when `addClusterPointEntry` reads the cluster entry's internal id: under parallel insertion other threads insert into (and rehash) the map, and the build aborted ("invalid qEMD dimensions") |
| `03-progress-log.diff` | `src/build/cluster_graph.cpp` | `GEM_BUILD_PROGRESS=N` prints `[PROGRESS] clusters= insertions= seconds=` every N clusters (stderr). Logging only |
| `04-codes-only-corpus.diff` | `src/encoding/corpus.cpp`, `src/index.cpp` | allows a corpus without float32 values for graph construction, which reads only the fine codes; `Index::search` throws on such a corpus. `gem_mvr build` uses it (saves 136-306 GB of memory and the time to read them); `gem_mvr search` loads the vectors as before. On a 3,000-document LoTTE subset the codes-only build returned search results identical to the with-vector build in all 200 query x setting rows |

Search code is unchanged apart from the check in patch 04.

## What GEM stores and how it builds and searches

- **Per token**: the float32 vector (512 B at D = 128, held in memory for the rerank) and one int32 fine-centroid
  code. **Per document**: a node of one HNSW-style graph (level 0; M = 24, so up to 48 links), about 240 B on disk.
  **Codebooks**: fine centroids (K x 128 float32), coarse (graph-cluster) centroids, and the cluster -> documents
  lists.
- **Prep** (`py/gem_prep.py`). Upstream takes the fine codebook and codes as given (from ColBERT/PLAID); we compute
  them as PLAID does: spherical k-means with K = 262,144 (PLAID's rule 2^floor(log2(16 sqrt(tokens))) for all three
  corpora, the GEM paper's value) over 256 K = 67,108,864 tokens sampled without replacement (seed 1234), 20
  iterations, then each token's maximum-inner-product centroid. With `--gpu` both run in CuPy (`py/kmeans_cupy.py`,
  faiss's spherical k-means including its empty-cluster split, FP32): on the paper's GH200 (aarch64) the conda-forge
  faiss-gpu bindings expose no GPU classes. Checked against faiss on the CPU (1M LoTTE tokens, K = 4,096, 20
  iterations): objective 842,981 vs 842,408. Then upstream's own coarse stage (`upstream/python/gem_preprocess`,
  unmodified, CPU faiss): spherical k-means of the K fine centroids into C graph clusters (1,000 iterations), and
  each document assigned to its `top_r` clusters by TF-IDF over its tokens' coarse labels.
- **Graph** (`gem_mvr build`). For each graph cluster, its first document is inserted, then the others in parallel;
  the distance between two documents is qEMD over their fine-code sets (earth mover's distance with cost
  1 - <c_i, c_j> from a dense K x K centroid inner-product table, 275 GB at K = 262,144; network simplex capped at
  1,000 iterations). A document in r clusters is inserted r times. Then a reachability repair and the save.
- **Search** (per query). Each query token is routed to its `nprobe` nearest graph clusters; the entries are the
  first document of each selected cluster and only members of those clusters are visited. Best-first traversal with
  beam `ef` scores documents by code-level MaxSim (per query token, the maximum over the document's distinct fine
  codes of <q, c>); the best `rerank_k` are rescored with exact float32 MaxSim and the top k = 100 returned. Every
  loss is therefore a candidate-generation loss (routing and traversal).

## Settings: the GEM paper, upstream's code and ours

The GEM paper (Sec. 4-5) uses a 262K fine codebook for LoTTE and MS MARCO, 10K coarse clusters for LoTTE and 40K for
MS MARCO, M = 24 and efConstruction 80 (upstream's defaults), chooses r per document with a decision-tree classifier
(mean memberships per document: LoTTE 5.8, MS MARCO 2.9), and adds "shortcut" edges from 20% of the training
queries. Upstream's code ships neither: the classifier is only a commented-out block in
`tests/reference/preprocess/tfidf_cluster.py` (no model, features or training) and `top_r` is a fixed cap (default
20); the shortcut edges are read from a file that is neither shipped nor generated. We use a fixed `top_r` whose mean
memberships come closest to the paper's adaptive value, and no shortcuts:

| Corpus | Documents | Tokens | K | C (graph clusters) | top_r | Memberships (per document) | GEM paper |
|---|---|---|---|---|---|---|---|
| LoTTE | 2,428,854 | 266,205,513 | 262,144 | 10,240 | 6 | 14,571,680 (5.999) | 5.8 |
| HotpotQA | 5,233,329 | 283,106,718 | 262,144 | 10,240 | 6 (LoTTE's) | 31,393,484 (5.999) | not in the paper |
| MS MARCO | 8,841,823 | 596,847,412 | 262,144 | 40,960 | 3 | 26,525,452 (3.000) | 2.9 |

Almost every document spans more coarse clusters than `top_r` (mean distinct coarse clusters per document: HotpotQA
36.0, MS MARCO 40.6), so the cap binds. The index directory is named after these settings,
`k<K>-c<C>-r<top_r>-m24-efc80`. The fine codebook is ours (PLAID-style), not the GEM authors' ColBERT centroids.

## Adapter (`adapter/gem_mvr.cpp`)

Upstream's public library API only (`gem::Index` build, repair, save, load, search), in place of upstream's NPY corpus
loader and benchmark loop. It reads our `emb.bin` and `doclens.bin` directly (GEM document id = our document id = the
position in `doclens.bin`) and our `queries.bin` (all 32 tokens per query), and the prep files from the index
directory.

- `gem_mvr build EMB DOCLENS PREP GRAPH_OUT [--m 24] [--ef-construction 80] [--seed 100] [--threads T]
  [--distance-budget BYTES] [--load-vectors 0|1] [--limit-docs N]`: upstream's build, reachability repair and save.
  `--distance-budget` must cover the 4 K^2-byte table (upstream's default is 4 GiB; we pass 300000000000);
  `--load-vectors 1` also loads the float32 vectors (not needed); `--limit-docs` builds over the first N documents
  only. It refuses to overwrite `GRAPH_OUT`; the last stderr line is
  `[BUILD] m= ef_construction= seed= build_s= repair_s= total_s= peak_rss_gib= graph=`.
- `gem_mvr search EMB DOCLENS PREP GRAPH QUERIES --plan PLAN [--k 100] [--first F] [--queries N] [--passes P]
  [--workers W] [--threads T]`: loads `emb.bin` fully into memory with the index, then runs every setting of the
  plan (settings outer loop, passes inner) with W concurrent queries (an atomic query counter, one workspace per
  worker, upstream's benchmark loop), each using T OpenMP/OpenBLAS threads. Output: a `{"config": ...}` line, one
  `{"query", "config", "pass", "ids", "ms", "stages"}` line per query and a
  `[RUN] mode=gem config= pass= queries= wall_ms= qps=` line per setting and pass, which `script/py/summarize.py`
  scores.

`search.sh`'s CONFIG `W<workers>` sets `--workers` (and `--threads 1`); its PLAN has one setting per line,
`NAME NPROBE EF RERANK_K`. Upstream requires `NPROBE <= C` and `EF >= RERANK_K >= k`; the parser reads
whitespace-separated groups of four and stops at the first that does not parse (no comment lines).

## Environments

- `gem` (build and search; `setup.sh` unpacks the measured environment from the data store): conda-forge python
  3.11.16, numpy 2.4.6, faiss-cpu 1.14.3, libopenblas 0.3.34 (pthreads), eigen 3.4.0 (upstream asks for Eigen3 3.3;
  do not take 5.x), zlib 1.3.2, cmake 4.4.3, ninja 1.13.2, created with
  `conda create -c conda-forge python=3.11 numpy faiss-cpu openblas "eigen=3.4.0" zlib cmake ninja`. The compiler is
  the system's `/usr/bin/g++` (the paper's machine: GCC 13), with `-march=native`.
- `gem-prep` (prep only; `index.sh` creates it): the paper's prep versions from conda-forge, python 3.11.16, numpy
  1.26.4, faiss-cpu 1.9.0, cupy 13.6.0, cuda-version 12.9 (cuBLAS 12.9.2, NVRTC 12.9.86), libopenblas 0.3.34. The
  paper's prep ran their linux-aarch64 builds on a GH200; the same versions exist as linux-64 builds, which conda
  picks on an x86-64 host.

## Building the paper's indexes: hardware, time, memory

Measured on the paper's builds (prep: one NVIDIA GH200 with 96 GB and 72 Arm cores; graph: AMD EPYC 9654 CPUs):

| Corpus | fine k-means | codes | coarse stage | prep total | prep peak RSS | graph build | graph peak |
|---|---|---|---|---|---|---|---|
| LoTTE | 3,804 s | 735 s | 1,433 s | 1.7 h | 192 GiB | 37.6 h on 64 CPUs | 386 GiB (vectors loaded) |
| HotpotQA | 3,611 s | 759 s | 1,536 s | 1.6 h | 200 GiB | 29.5 h on 64 CPUs | 261 GiB |
| MS MARCO | 4,109 s | 1,601 s | 5,637 s | 3.2 h | 345 GiB | 9.5 h on 192 CPUs | 267 GiB |

- Prep: the 34 GB token sample and a 4 GB block of scores stay on the GPU (about 40 GB of device memory); the peak
  host RSS is mostly pages of the memory-mapped `emb.bin`. All 262,144 centroids are used on every corpus.
- Graph: the K x K table dominates (275 GB = 256 GiB). LoTTE's graph was built before patch 04, with the float32
  vectors loaded; construction never reads them, so a codes-only build of it needs about as much as the others.
- The build is not bit-reproducible: parallel insertion makes the graph depend on thread scheduling (as in the
  original GEM build), and GPU arithmetic changes the codebook. `index.sh --download` fetches the paper's index
  (`graph.bin`, `codes.npy`, `lengths.npy`, `fine_centroids.npy`, `coarse_centroids.npy`,
  `coarse_cluster_info.txt`; 1.9 / 2.8 / 4.9 GB).
- Search holds `emb.bin` in memory (136.3 / 145.0 / 305.6 GB) plus the index; Table 4's peaks are 134-300 GiB.
