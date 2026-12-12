# MARS: Multi-Vector Retrieval with Fine-Grained Filtering on CPUs and SSDs

MARS is a multi-vector (ColBERT-style late-interaction) retrieval engine that serves its index from DRAM, from SSD,
or from both. A query passes through three stages, each reading one tier of the index: **token-level filtering**
probes an IVF of one-bit token codes and sums per-document scores with a partitioned reduction; **document-level
filtering** scores the candidates' one-bit token records exactly to pick a shortlist; **reranking** scores the
shortlist with eight-bit residuals. MARS runs these stages with AMX and AVX-512 kernels, places similar documents and
IVF leaves together so SSD reads are few and dense, and sizes each query's shortlist and residual reads from an error
model (uncertainty-guided reranking), so that every tier can live on SSD at little cost in throughput.

https://github.com/user-attachments/assets/cfb2043f-b7f7-46ea-aede-1257567b2c41

This repository holds MARS, the baselines the paper compares it with, and one script per table and figure of the
paper.

| Folder | What |
|---|---|
| [`mars/`](mars/) | the MARS engine (C++20; AVX-512 and AMX kernels; io_uring reads), its index builder, tests, and the `setup.sh` / `index.sh` / `search.sh` wrappers |
| [`baseline/`](baseline/) | one folder per baseline: PLAID, EMVB, LEMUR, GEM, IGP, and WARP (on its own XTR encoder). Each holds the upstream code at a pinned commit (vendored when its license allows, else fetched by `setup.sh`), our changes as separate patches, the adapter that feeds it our data, and its README and REPRODUCE |
| [`script/`](script/) | the experiments: `script/run.sh`, one script per table or figure, the settings each runs (`plans/`), the paper's measured values (`reference/`), the reports |
| [`note/`](note/) | [command-line usage and tuning](note/cli.md), [design notes](note/design.md), [data formats](note/formats.md) |
| [`dataset/`](dataset/) | the corpora and the indexes (not tracked; filled by `index.sh` or `script/run.sh prepare`) |

## Requirements

**Hardware.**
- x86-64 with AVX-512. The paper's kernels need AMX (Intel Sapphire Rapids or later); without AMX, MARS runs its
  AVX-512 / VNNI kernels (`KERNELS=auto`) and returns the same documents (except in the hybrid's progressive reranking,
  whose high-plane pass uses an int8 query only with AMX).
- NVMe SSDs for the placements with tiers on SSD. MARS stripes its SSD tiers over every drive in `DRIVES`, each with its
  own file system; one drive also works.
- DRAM by placement (the paper's three corpora at Recall@100 0.95): all-DRAM 44-111 GiB, hybrid 15-27 GiB, all-SSD
  1.2-2.0 GiB, plus 16-36 GiB to build an index. The in-memory baselines need up to about 310 GiB.
- Disk: the three corpora's embeddings and every system's indexes take about 1.5 TB (sizes per corpus in
  [`dataset/README.md`](dataset/README.md)); MARS's index takes 70-160 GB per corpus on the drives.

The paper's machine is an AWS i7i.metal-24xl: one Xeon Platinum 8559C (48 cores, 96 hyperthreads, AMX), 768 GiB DRAM,
six 3.75 TB NVMe instance-store drives, each its own ext4 file system.

**Software.**
- Linux with io_uring (the paper: Ubuntu 24.04).
- MARS: CMake >= 3.24, Ninja, a C++20 compiler with OpenMP (the paper: GCC 13), numactl, and python3 with numpy.
  liburing, fmt and Eigen are vendored.
- The experiments: the AWS CLI (to download from the data store; no AWS account needed), `sudo` (dropping the page
  cache, rewriting the SSD files before each SSD run, switching hyperthreading for the runs measured without it),
  fio (Figure 1b) and perf (Section 7.3).
- The baselines: each runs in the conda environment the paper measured it in, which `setup.sh` unpacks from the data
  store; each baseline's README says how the environment was created. LEMUR, IGP and GEM build parts of their indexes
  on an NVIDIA GPU, as the paper's indexes were built: LEMUR trains its model there, and IGP and GEM run k-means and
  assign each token to its nearest centroid. The GPU is for speed: LEMUR (`LEMUR_DEVICE=cpu`) and GEM
  (`baseline/gem/py/gem_prep.py` without `--gpu`) also run on the CPU, untested at full scale and much slower;
  `index.sh --download` fetches the paper's indexes instead.

**Configuration.** [`script/config.sh`](script/config.sh) describes the machine: where the data lives (`DATA`,
default `dataset/`) and the builds and results (`ROOT`, default `work/`), the drives (`DRIVES`), the CPUs and memory
node every run is bound to (`CPUS`, `NCPU`, `MEMNODE`), the kernels (`KERNELS`) and the drive profile (`DEVICE`). Every
value can be set in the environment. Put `dataset/` and `work/` on an SSD too (or point `DATA` and `ROOT` there). With
a single SSD, set `DRIVES=` (empty): MARS's tiers then stay as plain files under `dataset/`.

## Datasets

| Corpus | Documents | Tokens | Evaluation queries | Embeddings (float16) |
|---|---|---|---|---|
| LoTTE (pooled, dev) | 2.43 M | 266 M | 2,931 search queries | 68 GB |
| HotpotQA (BEIR) | 5.23 M | 283 M | 7,405 (test) | 72 GB |
| MS MARCO (passages) | 8.84 M | 597 M | 6,980 (dev.small) | 153 GB |
| Wikipedia (Figure 9) | 21.0 M | 2.56 B | 8,757 (Natural Questions dev) | 0.6 TB |
| MS MARCO v2 (Figure 9) | 138 M | 7.93 B | 8,184 (dev + dev2) | 1.9 TB |

Every corpus is a set of ColBERTv2 token embeddings (128 dimensions, unit norm) with the query embeddings and each
query's exact float32 MaxSim top-100 as ground truth; the three main corpora also have two held-out query sets and
human relevance labels. [`dataset/README.md`](dataset/README.md) gives the layout under `dataset/<corpus>/` and every
file format.

**Download from the data store (optional).** The three main corpora, the baselines' environments and indexes, and
MARS's partition and placement orders are in a public bucket on the Open Storage Network (OSN), an S3-compatible
object store read anonymously with the AWS CLI. [`script/s3.conf`](script/s3.conf) sets it (bucket, endpoint,
region; `STORE` may also point at a local copy with the same layout). Each `index.sh` fetches the corpus it needs
into `dataset/<corpus>/raw/`, so no separate download step is needed:

```bash
mars/index.sh lotte                     # fetches LoTTE's raw files, then builds MARS's index
```

The two larger corpora of Figure 9 (`wiki`, `msmarco2`) are in the store as well, with 0.6 and 1.9 TB of embeddings;
their section in [`dataset/README.md`](dataset/README.md) lists the files.

**Your own data.** Any other corpus name is read from local files only: place `emb.f16.bin`, `emb.bin` or `emb.npy`,
`doclens.bin`, `queries.bin` and `gt.tsv` in `dataset/<name>/raw/` (formats in [`dataset/README.md`](dataset/README.md))
and run `mars/index.sh <name>`.

## Building MARS and its index

```bash
mars/setup.sh                           # build (Release) into work/build/mars and run the tests (48)
```

```bash
mars/index.sh lotte                     # build MARS's index from scratch
```
```bash
mars/index.sh lotte --download          # or: rebuild the paper's index exactly, from its stored partition and orders
```

From scratch, `index.sh` runs `mars_build --onepass` with [`mars/build.json`](mars/build.json) (rotation, two-level
k-means into 524,288 IVF leaves, one-bit tiers, eight-bit residuals, placement of documents and leaves by similarity),
then splits the residuals into the high and low planes that progressive reranking reads. On the paper's machine this
takes 3-6 minutes per corpus at a peak of 16-36 GiB. Two builds from scratch share the partition but may order documents
differently. With `--download` (optional, from the data store), it fetches the paper's partition and placement orders
(a few GB), rebuilds the index from them in 1-2 minutes, and checks every file's checksum against the paper's index.

Output: `dataset/<corpus>/mars/final` (eight-bit residuals) and `dataset/<corpus>/mars/planes` (high and low planes), with
their tier files striped over `DRIVES`. `--variant fastscan|docorder|docorder-fastscan` adds the index variants the
ablations and Chimera-CPU use, and `--drives N` a copy over the first N drives (Figures 6 and 8); the experiments
build these when they need them.

## Using MARS

`mars/search.sh DATASET CONFIG PLAN` runs one search process over a plan of settings on a corpus's evaluation
queries, as the paper's runs do. `CONFIG` is a placement (`dram`: all DRAM, `hybrid`: residuals on SSD, `ssd`: all
SSD; each with progressive reranking), optionally followed by options joined with `+` (e.g. `hybrid+full8`: full
eight-bit reranking instead). A plan line is `NAME N_PROBE K_DOC C_SHORTLIST`:

```bash
echo "n32-k1800-c955 32 1800 0.955" > my.plan
mars/search.sh lotte hybrid my.plan > run.out          # DRY_RUN=1 prints the mars_search command instead
python3 script/py/summarize.py dataset/lotte/raw/gt.tsv run.out   # qps, latency, Recall@10/100, reads per setting
```

Called directly, the same run is:

```bash
work/build/mars/mars_search dataset/lotte/mars/planes dataset/lotte/raw/queries.bin \
    --tiers ram,ram,ssd --threads 96 --lanes 96 --plan my.plan --k 100 --warmup 500
```

[`note/cli.md`](note/cli.md) explains the inputs (embeddings, queries, bundles, plans), building and searching an
index of your own, each placement, the tuning knobs (n_probe, the number of candidates K_doc, the adaptive
shortlist's confidence C_shortlist, progressive reranking, lanes and threads) and the output.

## Reproducing the paper's tables and figures

`script/run.sh` prepares the systems and runs any table or figure end to end; each report prints the measured values
beside the paper's. [`script/README.md`](script/README.md) describes the measurement protocol and each experiment.

```bash
script/run.sh table4 --dry-run          # print every command the experiment runs (no data or build needed)
```
```bash
script/run.sh prepare                   # build every system and its indexes (--download: the paper's indexes)
```
```bash
script/run.sh table4                    # run Table 4 and print it beside the paper's values
```

Options: `--mars-only` (MARS alone; the reports use the paper's numbers for the baselines), `--system S,..`,
`--dataset D,..`, `--reps N` (default 3), `--queries N` (a quick check on the first N queries). `script/run.sh report
EXPERIMENT` rebuilds a report from results already measured (`work/results/<experiment>/`).

| Paper item | Command | Systems | Notes |
|---|---|---|---|
| Figure 1: (a) CPU time per query by stage; (b) SSD bandwidth needed vs available | `script/run.sh figure1` | MARS, Chimera-CPU, LEMUR | MS MARCO; needs fio; about 20 min |
| Tables 2 and 3: storage for document embeddings; corpora and query sets | `script/run.sh table2` | none | from the corpus files |
| Table 4: throughput and peak DRAM by placement, Recall@100 0.95 | `script/run.sh table4` and `script/run.sh chimera_cpu` | MARS, Chimera-CPU, all in-memory baselines | 5-7 h (MARS only: under 1 h); Chimera-CPU rows about 30 min |
| Figure 4: throughput-recall frontiers | `script/run.sh figure4` | MARS, all in-memory baselines | about 7 h |
| Table 5: throughput and relevance | `script/run.sh table5` | MARS, LEMUR, WARP-XTR | relevance from human labels |
| Figure 5: scoring kernels x reductions | `script/run.sh figure5` | MARS | about 1 h; hyperthreading off |
| Section 7.3: merge profiling | `script/run.sh merge_profile` | MARS | needs perf; 1.5-2 h |
| Table 6: techniques added one at a time, all SSD | `script/run.sh table6` | MARS, Chimera-CPU | 1.5-2.5 h |
| Table 7: reranking in the hybrid, Recall@100 0.99 | `script/run.sh table7` | MARS | about 30 min |
| Figure 6: the hybrid by drive count | `script/run.sh figure6` | MARS | six drives; ~750 GB per corpus for the drive copies |
| Figure 7: error models on held-out queries | `script/run.sh figure7` | MARS | 40-55 min per corpus |
| Section 7.7: unseen queries | `script/run.sh unseen` | MARS | held-out set 2 |
| Figure 8: drive scaling, p99 latency under load, single-query latency | `script/run.sh figure8` | MARS | load panel about 30 min per corpus; drive panel shares Figure 6's copies |
| Figure 9 and Section 7.9: larger corpora | `script/run.sh figure9` | MARS, Chimera-CPU, PLAID | Wikipedia's and MS MARCO v2's embeddings from the data store (2.5 TB); PLAID's MS MARCO v2 bar needs an md RAID 0 ([`script/sh/figure9.sh`](script/sh/figure9.sh)) |
| Table 8 and Section 7.10: index size and build cost | `script/run.sh table8` | MARS | about 15 min per corpus |

Table 1 (positioning of the engines) is qualitative.

## License

MARS's own code is released under the MIT License ([`LICENSE`](LICENSE)). Third-party code keeps its own license: the
libraries under [`mars/cpp/third_party/`](mars/cpp/third_party/README.md) (Eigen MPL-2.0, liburing MIT or LGPL-2.1,
{fmt} MIT), the RaBitQ kernels in [`mars/cpp/core/rabitq/`](mars/cpp/core/rabitq/NOTICE.md) (Apache-2.0, FFHT MIT), and
each baseline's upstream code under [`baseline/`](baseline/) (its README gives the license).
