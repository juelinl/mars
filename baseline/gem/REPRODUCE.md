# Reproducing the GEM baseline

Three steps, run from the repository root: `setup.sh` once per machine, `index.sh` once per corpus, `search.sh` per
experiment (`script/run.sh` calls all three). Paths, thread count and data store come from `script/config.sh`
(`ROOT`, `NCPU`, `STORE`). Background and measurements: [README.md](README.md).

## 1. Setup

```bash
baseline/gem/setup.sh
```

1. Fetches https://github.com/sigmod26gem/sigmod26gem at `ee69e35e7026240f6ed50a42c5bafa19425241b2` into
   `baseline/gem/upstream/` and applies `patches/01-04` (it has no license, so it is not redistributed).
2. Unpacks the measured conda environment `gem` (`$STORE/envs/gem.tar.gz`, SHA-256 checked) into `$ROOT/envs/gem`.
3. Builds `adapter/` with upstream as a subproject (CMake, Ninja, Release, `-march=native`, `/usr/bin/g++`) into
   `$ROOT/build/gem/gem_mvr`; logs `$ROOT/build/gem.cmake.log` and `gem.build.log`.

Needs Linux x86-64, git and the system g++ (the paper's machine: GCC 13). Build on the machine that runs the searches:
the binary is compiled for its CPU.

## 2. Index

```bash
baseline/gem/index.sh lotte                  # from scratch: prep on one GPU, then the graph on the CPU (1-3 days)
```
```bash
baseline/gem/index.sh lotte --download       # the paper's index, from $STORE/lotte/gem/k262144-c10240-r6-m24-efc80/
```

Both first fetch the corpus's inputs into `$DATA/<d>/raw/`, including the float32 `emb.bin` (restored from the
store's float16 copy and checked against its SHA-256): the prep reads it and the search keeps it in memory. Both write
`$DATA/<d>/gem/<index>/` with the six files `search.sh` reads:

| File | Content | LoTTE / HotpotQA / MS MARCO |
|---|---|---|
| `graph.bin` | the document graph | 0.58 / 1.26 / 2.12 GB |
| `codes.npy` | int32 fine code per token | 1.06 / 1.13 / 2.39 GB |
| `lengths.npy` | int32 tokens per document (= `doclens.bin`) | 10 / 21 / 35 MB |
| `fine_centroids.npy` | float32 [262,144, 128] | 134 MB |
| `coarse_centroids.npy` | float32 [C, 128] | 5.2 / 5.2 / 21 MB |
| `coarse_cluster_info.txt` | line c: the documents of graph cluster c | 110 / 244 / 209 MB |

An index directory that exists is not rebuilt or fetched again; remove it (and `<index>.work`) to start over.

### From scratch

Needs one NVIDIA GPU with about 40 GB of free memory and a driver for CUDA 12.9 (575 or newer); the host memory for
the graph build (about 260 GiB) and for the prep (its RSS peaked at 192-345 GiB, mostly pages of the memory-mapped
`emb.bin`); and conda or mamba (`CONDA=...`; else micromamba 2.0.5 is downloaded). `CUDA_VISIBLE_DEVICES` picks the
GPU. `index.sh` runs, for corpus `<d>` with `R=$DATA/<d>/raw` and the work directory `W=$DATA/<d>/gem/<index>.work`:

```bash
# once: the prep environment (the paper's versions; conda-forge's linux-64 or linux-aarch64 builds)
conda create -y -p $ROOT/envs/gem-prep --override-channels -c conda-forge python=3.11.16 numpy=1.26.4 \
    faiss-cpu=1.9.0 cupy=13.6.0 cuda-version=12.9 libopenblas=0.3.34
# prep: fine k-means and codes on the GPU, coarse stage on the CPU          -> <index>.prep.log
OMP_NUM_THREADS=$NCPU $ROOT/envs/gem-prep/bin/python -s baseline/gem/py/gem_prep.py $R/emb.bin $R/doclens.bin $W \
    --gpu --fine 262144 --graph-clusters C --top-r TOP_R --threads $NCPU
rm $W/init_cluster_info.txt $W/coarse_cluster_labels.npy                    # nothing reads them
# graph, CPU only                                                            -> <index>.graph.log
OMP_NUM_THREADS=$NCPU OPENBLAS_NUM_THREADS=$NCPU GEM_BUILD_PROGRESS=64 $ROOT/build/gem/gem_mvr build \
    $R/emb.bin $R/doclens.bin $W $W/graph.bin --m 24 --ef-construction 80 --seed 100 --threads $NCPU \
    --distance-budget 300000000000
mv $W $DATA/<d>/gem/<index>
```

| Corpus | `<index>` | C | TOP_R | Memberships (paper's index) | Prep (one GH200) | Graph (paper's build) |
|---|---|---|---|---|---|---|
| `lotte` | `k262144-c10240-r6-m24-efc80` | 10,240 | 6 | 14,571,680 | 1.7 h | 37.6 h on 64 CPUs |
| `hotpot` | `k262144-c10240-r6-m24-efc80` | 10,240 | 6 | 31,393,484 | 1.6 h | 29.5 h on 64 CPUs |
| `msmarco` | `k262144-c40960-r3-m24-efc80` | 40,960 | 3 | 26,525,452 | 3.2 h | 9.5 h on 192 CPUs |

The prep's other settings are `gem_prep.py`'s defaults, as in the paper's runs: 20 k-means iterations over
256 x 262,144 tokens sampled with seed 1234, 1,000 coarse iterations. The graph build's distance budget must cover the
dense 262,144^2 float table (275 GB); upstream's 4 GiB default refuses to build.

**Restarts.** A rerun of `index.sh` skips what is finished: the fine codebook and codes (written atomically, so a
rerun after an interrupted coarse stage runs only the coarse stage), the prep (`$W/.prep.done`), the graph
(`$W/graph.bin`, renamed from `graph.bin.part` when the build succeeds). An interrupted graph build starts over.

**Checks.** `<index>.prep.log`: `used_centroids=262144`. `index.sh` logs the number of cluster memberships next to
the paper's (the table above). `<index>.graph.log`: `[LOAD] documents= tokens= fine_centroids=262144 graph_clusters=C`
(LoTTE 2,428,854 / 266,205,513; HotpotQA 5,233,329 / 283,106,718; MS MARCO 8,841,823 / 596,847,412), `[PROGRESS]`
lines every 64 clusters whose final `insertions` approach the memberships, and `[BUILD] ... peak_rss_gib=`.

The index has the paper's configuration but not its bytes: the k-means runs in floating point on another GPU, and
the parallel insertion makes the graph depend on thread scheduling. `--download` gives the paper's index exactly.

## 3. Search

```bash
baseline/gem/search.sh lotte W96 PLAN
```
```bash
DRY_RUN=1 baseline/gem/search.sh lotte W96 PLAN   # print the command instead
```

It runs one process over the evaluation queries (`QUERIES`: LoTTE 2,931, HotpotQA 7,405 test, MS MARCO 6,980 dev;
`NQ=N` runs the first N), k = 100, one pass per setting:

```bash
$ROOT/build/gem/gem_mvr search $R/emb.bin $R/doclens.bin $I $I/graph.bin QUERIES --plan PLAN --first 0 \
    --queries NQ --passes 1 --workers 96 --threads 1           # I = $DATA/<d>/gem/<index>
```

- **CONFIG** `W<workers>`: that many concurrent queries over one loaded index, one thread each (Table 4: `W96`, and
  `W48` for two HotpotQA cells).
- **PLAN**: one setting per line, `NAME NPROBE EF RERANK_K`: graph clusters probed per query token, traversal beam,
  candidates rescored with exact float32 MaxSim. Upstream requires `NPROBE <= C` and `EF >= RERANK_K >= 100`. No
  comment lines: the parser reads groups of four fields and stops at the first that does not parse. Table 4's
  settings are the `gem` rows of `script/plans/table4.tsv` (e.g. `g64e8000r2048 64 8000 2048` for LoTTE at
  Recall@100 0.90).
- **Output** (stdout): one JSON line per query (`ids`, `ms`) and a `[RUN] ... qps=` line per setting;
  `python3 script/py/summarize.py GT OUT` gives throughput and recall per setting. stderr: `[LOAD] ...` with the load
  time and peak RSS.

Loading reads `emb.bin` into memory (136 / 145 / 306 GB) and checks every value; the process peaks at 134-308 GiB
(Table 4). On a machine with several memory nodes, the MS MARCO index may not fit in one.
