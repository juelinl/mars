# MARS from the command line

MARS has three programs, built by `mars/setup.sh` into `$ROOT/build/mars/` (`work/build/mars/` by default):

| Program | Does |
|---|---|
| `mars_build` | builds an index (a *bundle*) from token embeddings |
| `mars_bundle` | splits the residuals into the high and low planes that progressive reranking reads (`planes`), prints a bundle (`info`) |
| `mars_search` | searches a bundle with a query file and prints one JSON row per query |

`mars/index.sh` and `mars/search.sh` wrap them with the paper's settings for the corpora under `dataset/`. Use the
wrappers to reproduce the paper, or call the programs directly for your own data. `mars_search --help` lists every
option; this note covers the inputs and the options that matter for tuning.

## How a query runs

A query is a set of token embeddings (32 x 128 for ColBERTv2). MARS answers it in three stages, each reading one tier
of the index:

1. **Token-level filtering** (IVF tier, plus a small router): the router picks, for each query token, the n_probe IVF
   leaves closest to it, then the scan scores the one-bit codes in those leaves against the query and the partitioned
   document-score reduction merges the per-token maxima into a score per document. The K_doc best documents go on.
2. **Document-level filtering** (flat tier): each candidate's one-bit token records are scored exactly against the
   query (MaxSim on one-bit codes) to pick a shortlist.
3. **Reranking** (residual tier): the shortlist is scored with eight-bit residuals and the top `k` are returned. The
   *adaptive shortlist* sizes the shortlist per query from an error model (`--c-shortlist`), and *progressive
   reranking* reads each document's high plane (the high four bits) first and its low plane (the low four bits) only
   when it can change the top `k`.

Each tier can live in DRAM or on SSD (`--tiers`). The paper's placements, each with progressive reranking by default
(`mars/search.sh` config `+full8`, e.g. `hybrid+full8`: full eight-bit reranking instead):

| Placement | `--tiers` | `mars/search.sh` config | DRAM (paper, 0.95 setting) |
|---|---|---|---|
| all DRAM | `ram,ram,ram` | `dram` | 44-111 GiB |
| hybrid | `ram,ram,ssd` | `hybrid` | 15-27 GiB |
| all SSD | `ssd,ssd,ssd` | `ssd` | 1.2-1.9 GiB |

## Inputs

**Token embeddings** (for `mars_build`). `emb.f16.bin` or `emb.bin`: `int32 N`, `int32 D`, then `N x D` float16 or
float32 rows, every token of every document, documents in id order. A float16 or float32 `N x D` `.npy` array works
too and is needed beyond 2^31 tokens. `doclens.bin`: `int32 M`, then the `M` document lengths. The rows should be
unit-normalized ColBERT-style token embeddings. Details: [`dataset/README.md`](../dataset/README.md).

**Queries** (for `mars_search`). `queries.bin`: `int32 Q`, `int32 L`, `int32 D`, then `Q x L x D` float32 (ColBERTv2:
L = 32, D = 128).

**Bundle.** A directory with `manifest.json`, the tier files (or `.stripes` lists pointing to the drives they are
striped over), and the build configuration. `mars/index.sh` writes two per corpus: `final` (eight-bit residuals) and
`planes` (the same index with the residuals split into high and low planes, for progressive reranking). Format:
[`formats.md`](formats.md).

**Plan** (`--plan FILE`). One setting per line; the process runs each setting over every query in turn:

```
NAME N_PROBE K_DOC [C_SHORTLIST|SHORTLIST [C_LOW]]
```

For example, `n32-k1800-c955 32 1800 0.955` (adaptive shortlist with C_shortlist 0.955), `n48-k1800-s424 48 1800 424`
(a fixed shortlist of 424 documents), or `n32-k1800-c955-l98 32 1800 0.955 0.98` (also C_low 0.98). Omitted columns
take the options' values (`--c-shortlist` or `--shortlist`, `--c-low`). Lines starting with `#` are comments. Without
`--plan`, `--nprobe`, `--k-doc`, `--c-shortlist` (or `--shortlist`) and `--c-low` give one setting.

## Building an index

```bash
B=work/build/mars
$B/mars_build --defaults dataset/lotte/raw/emb.f16.bin dataset/lotte/raw/doclens.bin > my.json   # every key, defaults filled in
$B/mars_build --onepass my.json dataset/lotte/mars/final /mnt/d0/mars-lotte-final /mnt/d1/mars-lotte-final ...  # one shard folder per drive (optional)
$B/mars_bundle planes dataset/lotte/mars/planes --shard-root /mnt/d0/mars-lotte-planes ... --stripe-unit 524288
```

`--onepass` reads the embeddings and thread count from the configuration (`data`, `doclens`, `threads`; `mars/index.sh`
fills them in). `mars/index.sh` does exactly this from `mars/build.json` (and links `final` into `planes` before splitting the planes);
prefer it for the paper's corpora. With shard roots, the tier files are striped over the drives in 512 KiB units and
MARS reads every drive in parallel; without them, they are plain files in the bundle.

The build knobs that matter (`mars/build.json`; `mars/cpp/construction/onepass_build.hpp` documents all of them):

| Key | Paper | Meaning |
|---|---|---|
| `partition.leaves` | 524,288 (2.1 M Wikipedia, 8.4 M MS MARCO v2) | IVF leaves (fine clusters). More leaves: fewer tokens per leaf, so each probe scans less, but more probes are needed for the same recall |
| `partition.parents` | 4,096 (8,192 MS MARCO v2) | coarse clusters of the two-level k-means; the router searches these first |
| `partition.sample` | 32 M tokens (128 M, 512 M) | the k-means sample, about 61 tokens per leaf for every corpus |
| `partition.backend` | `amx-bf16` | the k-means kernel (`index.sh` switches to `auto` without AMX) |
| `router.bits`, `router.leaves` | 4, int8 | the router's code width and its int8 leaf scorer |
| `residual.bits` | 8 | residual width (the planes split it into 4 + 4) |
| `threads` | 96 | build threads |

On the paper's machine a build takes 3-6 minutes at 16-36 GiB peak for the three main corpora (Table 8).

## Searching

The wrappers' runs, with `$C` the CPUs (`numactl` binding as the paper's runs):

```bash
B=work/build/mars; D=dataset/lotte; Q=$D/raw/queries.bin
# all DRAM: 96 lanes of one thread
numactl --physcpubind=0-95 --membind=0 $B/mars_search $D/mars/planes $Q --tiers ram,ram,ram \
    --threads 96 --lanes 96 --plan my.plan --k 100 --warmup 500 --kernels amx --device i7i
# hybrid: residual planes on SSD
numactl --physcpubind=0-95 --membind=0 $B/mars_search $D/mars/planes $Q --tiers ram,ram,ssd \
    --threads 96 --lanes 96 --plan my.plan --k 100 --warmup 500
# all SSD: one lane of one thread per physical core (siblings idle)
numactl --physcpubind=0-47 --membind=0 $B/mars_search $D/mars/planes $Q --tiers ssd,ssd,ssd \
    --threads 48 --lanes 48 --plan my.plan --k 100 --warmup 500
```

Or, for the corpora under `dataset/`: `mars/search.sh lotte hybrid my.plan` (`DRY_RUN=1` prints the command; the
configs and options are listed in its header).

### Tuning knobs

The first three are the per-setting knobs the paper tunes (n_probe, K_doc, C_shortlist: the plan's columns); for a recall target, run a plan over a
grid of them and keep the fastest setting that reaches the target.

| Option | Default | What it trades |
|---|---|---|
| `--nprobe N` | 96 | n_probe, the IVF leaves probed per query token (token-level filtering). The main recall knob: more leaves find more true neighbors but scan and merge more entries. Paper settings: 14-81 |
| `--k-doc N` | 1,800 | K_doc, the documents kept after the IVF scan for document-level filtering. More candidates recover documents the one-bit scan ranked low, at the cost of reading and scoring more flat records (expensive when the flat tier is on SSD). Paper: 900-5,200 |
| `--c-shortlist C` | 0.975 | C_shortlist, the adaptive shortlist's confidence: each query reranks the candidates whose one-bit score could, with probability C, reach its top k. Higher C: larger shortlists, higher recall, more residual reads. Paper: 0.86-0.96. `0` uses `--shortlist` |
| `--shortlist N` | 300 | a fixed shortlist length instead (the plan's integer fourth column) |
| `--k N` | 100 | results per query |
| `--c-low C` | 0.99 | C_low, progressive reranking's confidence: a document skips its low plane only when that skip is right with probability >= C (the paper fixes it at 0.99; a plan's fifth column sets it per setting) |
| `--top-m M` | 10 | progressive reranking: the first M results in exact eight-bit order; the rest of the top k ordered by the high plane |
| `--progressive auto\|on\|off` | auto | progressive reranking whenever the bundle has planes (`off`: full eight-bit residuals) |
| `--router-probes N\|auto` | auto | coarse clusters the router probes per token: clamp(nprobe, 32, 256) |
| `--fill-missing auto\|on\|off` | auto | a candidate with no kept match for a query token gets 0.5 x that token's mean kept score instead of 0 |

Placement and execution:

| Option | Default | Meaning |
|---|---|---|
| `--tiers I,F,R` | `ram,ssd,ssd` | where the IVF, flat and residual tiers live (`ram` or `ssd` each) |
| `--threads N` | every allowed CPU | worker threads |
| `--lanes N` | 1 | queries in flight; each gets threads / lanes threads. Throughput runs use one thread per lane (96 x 1 in DRAM and the hybrid, 48 x 1 on the physical cores all on SSD) |
| `--warmup N` | 0 | queries run unmeasured first (keeps start-up out of the numbers; the paper uses 500) |
| `--queries N`, `--first Q` | all, 0 | a slice of the query file |
| `--kernels auto\|amx\|vnni\|avx512\|scalar` | auto | scoring kernels (the paper: AMX). Results are the same on every kernel except the hybrid's progressive reranking, whose high-plane pass uses an int8 query only with AMX |
| `--device auto\|i7i\|generic\|FILE` | auto | how SSD reads are sized and merged (`i7i`: the paper's drives); sets bytes read, not results |
| `--io sync\|pipeline` | sync | SSD reads on the query's own threads with io_uring, or a cross-query pipeline |
| `--page-mates on\|off` | off | with the flat tier on SSD, also refine documents whose records sit in pages already read (`mars/search.sh` turns it on) |
| `--arrival-qps X` | | open loop: Poisson arrivals at X queries/s (with `--arrival-window-s`), latency from arrival |

The remaining options select the alternatives the paper's ablations compare; the defaults are MARS's. Among them,
`--reduce partitioned|merge|dense` picks how the merge turns token matches into document scores (MARS's partitioned
document-score reduction, WARP's sorted-list merge, or dense arrays indexed by document ID as in Chimera), and
`--regroup bins16|csr` the partitioned reduction's input (the partitioned bins the scan appends to, or per-bucket runs
regrouped after the scan); also `--scan-query-bits`, `--refine-kernel`, `--rerank-kernel`, `--range-docs`,
`--reduce-state`, and the `--progressive-*` options of progressive reranking.
`--print-config` prints the effective configuration.

### Output

`mars_search` prints, per setting, a `[RUN]` line with the throughput (`qps=`) and a `[DISK]` line with what the
drives served, and one JSON row per query with its latency, per-stage times (`--profile`: reads and bytes per stage)
and the top-k document ids. The stages follow the paper's: `ivf_route` and `ivf_scan` (IVF search), `merge`,
`doc_filter` (document-level filtering) and `rerank`, after `query_prep`. [`formats.md`](formats.md) lists every
field. Recall and latency per setting:

```bash
python3 script/py/summarize.py dataset/lotte/raw/gt.tsv run.out    # qps, p50/p95, Recall@10/100, reads, MB, stage ms
```
