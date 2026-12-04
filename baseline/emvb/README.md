# Baseline: EMVB (bit-vector prefiltering + PQ late interaction, CPU)

EMVB run on our precomputed ColBERTv2 token embeddings. The commands that set it up, build its index and run it:
[REPRODUCE.md](REPRODUCE.md).

## Upstream

| | |
|---|---|
| Repository | https://github.com/CosimoRulli/emvb (Nardini, Rulli, Venturini, *Efficient Multi-vector Dense Retrieval with Bit Vectors*, ECIR 2024) |
| Commit | `3d0f014b991ef991b017715293058f62886b4907` (2025-10-21; code last changed 2024-10-01) |
| Location | `upstream/`, fetched at that commit by `setup.sh` (not redistributed: no license) |
| Submodules | `external/faiss` = https://github.com/CosimoRulli/faiss `dfb4f73` (faiss 1.7.4 + `ProductQuantizer::precompute_distance_table`), `external/cnpy` `4e8810b`, `external/cmd_line_parser` `3877610`; fetched at these commits by `setup.sh` |
| License | none in the repository; the README's "citation license" asks users to cite the paper. faiss fork: MIT |

## Changes to upstream (`patches/`, applied by `setup.sh`)

| Patch | File | What and why | Output effect |
|---|---|---|---|
| `01-includes.diff` | `include/DocumentScorer.hpp` | add `<iterator>`, `<sstream>`, `<map>`: GCC 12.3 stops with "'istream_iterator' is not a member of 'std'" | none |
| `02-bitvector-reset.diff` | `include/DocumentScorer.hpp` (`compute_hit_frequency`) | the per-centroid query bit vectors were cleared only after phase 2's top-n selection; when `n-doc-to-score` >= the candidate count it returned early and the next query's popcounts included this query's bits | changes results of queries that follow such a query |
| `03-start-sorted-size.diff` | `include/DocumentScorer.hpp` (constructor) | `start_sorted` (ids of centroids above `thresh` for one query term) had a fixed 50,000 entries; with 2^17-2^18 centroids a low `thresh` overruns it. Now max(50,000, centroids + 16) | none where upstream did not overflow |
| `04-faiss-pq-table-leak.diff` | faiss fork `faiss/impl/ProductQuantizer.{h,cpp}` | `precompute_distance_table` did `new float[nx*ksub*M]` on every query and never freed it (4 MiB per query at m = 128): peak memory grew with the number of queries served. Allocated once, reused | none (values identical) |
| `05-stage-timer.diff` | `include/DocumentScorer.hpp` | a public time point that `find_candidate_docs` sets once the probes are chosen, so the driver can split phase 1 into routing and the union of the probed lists (stage breakdown) | none (clock reads only; ranked ids identical) |

## Build (`setup.sh`, `CMakeLists.txt`)

A conda environment at `$ROOT/envs/emvb` from conda-forge (`mkl-devel`, `mkl-include`, `faiss-cpu` 1.8, `numpy`,
`cmake` < 4, Python 3.11; with conda, mamba, or micromamba 2.0.5, downloaded when neither is found), then one CMake
build of upstream's driver `perf_emvb`, its faiss fork (linked statically; MKL `lp64` + `gnu_thread`) and our driver
`mvr_emvb` into `$ROOT/build/emvb`, all with upstream's flags (`-O3 -ffast-math -march=native -mavx512f -mavx512vl
-mavx512bw`). Needs Linux x86-64 with AVX-512, GCC >= 12 and zlib headers. The same environment's Python (faiss 1.8.0,
numpy) builds the index.

## Driver (`adapter/mvr_emvb.cpp`)

Upstream's driver `src/perf_emvb.cpp` runs one query at a time on one thread (`omp_set_num_threads(1)`), reads
queries from `INDEX/query_embeddings.npy`, writes a TSV and prints the mean time. `mvr_emvb` keeps exactly that
execution (one `DocumentScorer`; per query the four phase calls of `perf_emvb.cpp` in the same order with the same
arguments) and adds:

- queries from our `queries.bin` rows `[first, first+nq)` (32 x 128; EMVB needs exactly 32 query vectors);
- a plan of settings `ID NPROBE THRESH N_DOC_TO_SCORE OUT_SECOND_STAGE THRESH_QUERY` (upstream's `-nprobe -thresh
  -n-doc-to-score -out-second-stage -thresh-query`; `OUT_SECOND_STAGE` must be >= k), P passes, `--warmup W` untimed
  queries per setting;
- the common output: one JSON row per query (`ids`, `scores`, `ms`, per-stage ms) and `[RUN] ... qps=` per setting
  and pass; `ms` is `perf_emvb`'s timed span (phase 1 start to phase 4 end: no I/O, query encoding precomputed);
- multi-process throughput (`--workers W --cpus LIST`): the index is loaded once and W single-threaded workers are
  forked (index pages shared copy-on-write); worker w serves queries w, w + W, ... pinned to the w-th CPU of
  `--cpus`; per setting each worker first runs its warm-up queries; each pass starts all workers together, wall =
  start to the last worker done, qps = nq / wall.

Loading reads every array into RAM (upstream `cnpy::npy_load`) and parses `centroids_to_pids.txt`; peak RSS of one
loaded `pq128` index: LoTTE 36.3 GiB, HotpotQA 38.8 GiB, MS MARCO 81.1 GiB. `perf_emvb` writes k rows per query even
when fewer results exist (it reads past the result vector); `mvr_emvb` writes the results it has and counts short
queries in the `[RUN]` line (`short=`).

**Checks:** on a 50,000-document LoTTE subset index, `mvr_emvb` (`--tsv`) writes TSVs byte-identical to `perf_emvb`
(both with patches 01-04) for 3 settings x 2 passes x 200 queries, and so does the multi-process mode with 8 workers.
On a full LoTTE index, 24 workers return the same ranked ids as one process for all 1,000 queries tested.

## Index (`py/emvb_build.py`)

Upstream builds EMVB indexes from a faiss `IndexIVFPQ` (2^18 k-means centroids, PQ with 8 bits per code) through
`ConvertFaissIndex.ipynb`; the authors' prebuilt indexes are no longer online and were built from other embeddings.
We build from our token embeddings and **reuse PLAID's coarse partition**: the centroids and per-token assignments of
PLAID's eight-bit index (LoTTE 2^17 centroids, HotpotQA and MS MARCO 2^18) become EMVB's IVF, and only the product
quantizer is trained. EMVB scores a token as <q, c> + <q, PQ(x - c)> for whatever centroid c the token is assigned
to, so this is a valid EMVB index; it gives EMVB exactly PLAID's partition and avoids a second k-means over 2^17-2^18
centroids. JMPQ (upstream's MS MARCO option) is not used: it fine-tunes the query encoder, which our fixed query
embeddings exclude.

The paper uses m = 128 (`pq128`): faiss `ProductQuantizer(128, 128, 8)` trained on the residuals (token minus its
PLAID centroid) of 262,144 tokens, 64 random ranges of 4,096 (seed 0), then every token's residual encoded. The
builder also makes other PQ sizes and OPQ (`--variants pq32 opq64 ...`), which the paper does not use. Output:

| Directory | Files |
|---|---|
| `shared/` | `index_assignment.npy` (uint64 [N]: PLAID's centroid of every token, the dtype upstream reads), `centroids_to_pids.txt` (line c: the sorted distinct documents with a token in centroid c), `doclens.npy` (int32 [M]), `plaid_centroids.npy`, `shared.json` |
| `pq128/` | `residuals.npy` (uint8 [N][128]), `pq_centroids.npy`, `centroids.npy` (float32 [C][128]), `train.json`, `build.json`, links to the shared files |

The builder reads PLAID's index as upstream writes it, chunk by chunk (`{i}.codes.pt`, `doclens.{i}.json`, plus
`centroids.pt`, `ivf.pid.pt`): the concatenation upstream's `colbert.utils.coalesce` writes to `0.codes.pt` and
`doclens.0.json`. The paper's build read that coalesced copy; reading the chunks gives the same arrays without a
second copy of the index. It checks that PLAID's document lengths equal `doclens.bin` (token order) and that its
centroid-to-documents lists equal PLAID's `ivf.pid.pt`, and reports how often PLAID's assignment equals the float32
argmax over the centroids: 99.50% / 99.63% / 99.61% (LoTTE / HotpotQA / MS MARCO) for the paper's PLAID indexes,
which assigned in float16 on a GPU. The residual is always taken against PLAID's centroid.

The paper's index (two-socket Xeon Silver 4214R, 48 threads, faiss 1.8.0):

| | LoTTE | HotpotQA | MS MARCO |
|---|---|---|---|
| documents / tokens | 2,428,854 / 266,205,513 | 5,233,329 / 283,106,718 | 8,841,823 / 596,847,412 |
| (centroid, document) pairs, equal to PLAID's `ivf.pid.pt` | 186,632,535 | 221,576,293 | 389,524,280 |
| `pq128` training (16 threads), sample residual MSE | 133 s, .000173 | 135 s, .000144 | 126 s, .000176 |
| disk, `shared` + `pq128` | 3.4 + 32 GiB | 3.9 + 34 GiB | 7.5 + 71 GiB |

Building HotpotQA's took 27 min in all; the LoTTE and MS MARCO indexes were encoded in one pass with four other
quantizers, so their times do not apply. `emvb_build.py` sets `OPENBLAS_NUM_THREADS=1` before importing numpy and
faiss: conda-forge faiss links pthreads OpenBLAS, and its threads on top of faiss's OpenMP threads made OPQ training
spin for over 14 minutes on 46 cores.

**Check of the from-scratch build** (first 30,000 LoTTE documents, over PLAID's from-scratch eight-bit index):
`index.sh` (float16 embeddings, PLAID's chunk files, 8 parts) and a build from the float32 embeddings, the
upstream-coalesced PLAID copy and 2 parts wrote byte-identical arrays. `mvr_emvb` over the index reached R@100 0.972
at (16, 0.3, 32000, 4000, 0.5) on 50 queries against an exact float32 MaxSim top-100 over the subset.
