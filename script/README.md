# Running the paper's experiments

Everything here drives the systems through one interface. `mars/` and each `baseline/<system>/` provide three
scripts, and the experiments only call those:

| Script | Does |
|---|---|
| `setup.sh` | builds the system for this CPU (baselines: fetch upstream at its pinned commit, apply `patches/`, unpack the measured conda environment) |
| `index.sh DATASET [--download]` | fetches the corpus into `dataset/` and builds the system's index from scratch on one machine; `--download` fetches the index the paper measured instead (MARS: its partition and orders, from which the identical index is rebuilt in minutes) |
| `search.sh DATASET CONFIG PLAN` | runs one process over a plan of settings on the corpus's evaluation queries (`QSET=heldout` or `heldout2`: a held-out set) and prints the results in a common format: one JSON line per query (`ids`, `scores`, `ms`) and a `[RUN] ... qps=` line per setting |

`CONFIG` names how the system runs, which is part of what a table cell reports: the MARS placement (`dram`, `hybrid`,
`ssd`, each with progressive reranking), optionally with options joined by `+` (`dram+full8+nofill+profile`,
`ssd+full8+rabitq+docorder`),
or a baseline's concurrency and index variant (`F96`, `8bit/T2-W24`, `W96`, ...). Each `search.sh` explains its own `CONFIG` and plan format in
its header. `DRY_RUN=1` makes it print the command instead of running it.

## Layout

| Path | What |
|---|---|
| `run.sh` | the entry point: `prepare`, an experiment, or `report` |
| `config.sh` | the machine and the data (`dataset/`, CPUs, memory node, drives, kernels); every value can be set in the environment |
| `s3.conf` | the data store: the public OSN bucket (S3 bucket, endpoint, region, folder) read anonymously, or credentials (an AWS CLI profile) for a private copy, and where MARS's partition and orders are; `STORE` replaces it with any s3:// URL or local directory |
| `sh/common.sh` | shell helpers: fetching from the store, the measurement wrapper, drive refresh, repeat order |
| `py/memrun.py`, `py/summarize.py` | peak memory (PSS of the process tree) around every run; throughput and recall per setting |
| `sh/<item>.sh` | one script per table or figure: which corpora, systems, configurations and repeats |
| `plans/<item>.tsv` | what each experiment runs: every cell's configuration and setting, frozen from the paper's runs (`plans/README.md`) |
| `reference/<item>.tsv` | what the paper measured: every cell's values, which the report prints beside a run's (`reference/README.md`) |
| `py/<item>.py` | turns an experiment's results into the table or figure, with the paper's values beside them (`py/reference.py` reads the plans and the reference values) |

## Quick start

```bash
script/run.sh table4 --dry-run                    # every command Table 4 runs (no data or build needed)
```
```bash
script/run.sh prepare --system mars --dataset lotte              # build MARS and its LoTTE index (minutes)
```
```bash
script/run.sh prepare --download                                 # every system, the paper's indexes
```
```bash
script/run.sh table4 --system mars --dataset lotte --reps 1 --queries 300   # a quick check, minutes
```
```bash
script/run.sh table4                              # the whole table: about 5-7 hours on the paper's machine
```
```bash
script/run.sh prepare --mars-only --download && script/run.sh table4 --mars-only   # MARS's cells only
```

**MARS only.** `--mars-only` (on `prepare` and every experiment) prepares and runs MARS alone: no baseline environment,
index or process. Each report then compares MARS with the paper's numbers for the baselines and marks those comparisons
(Table 4's and Table 5's speedups over the paper's LEMUR cells, Figure 1a's LEMUR bar and Figure 4's baseline curves
from the paper). Tables 6-8, Figures 5-8, `unseen`, `chimera_cpu` and `merge_profile` involve MARS only (Chimera-CPU
runs on MARS's engine); Tables 2 and 3 need no runs. A MARS-only Table 4 (9 processes per repeat) takes under an hour.

Results go to `$ROOT/results/<item>/` (with `--queries N`, to `<item>-qN/`, never mixed with full runs). A restarted
experiment skips the processes it already finished. `script/run.sh report table4` rebuilds the table from them.

## Building the indexes from scratch

`index.sh` without `--download` builds on one machine. Times are the paper's builds, on the hardware named; "not
measured" means the from-scratch path was tested on a corpus subset only.

| System | Hardware | Per corpus (LoTTE / HotpotQA / MS MARCO) |
|---|---|---|
| MARS | CPU (the paper's machine) | 179 / 197 / 380 s with the plane split, peak 16 / 19 / 36 GiB (Table 8; `script/run.sh table8` measures it) |
| PLAID (4-bit and 8-bit) | CPU | not measured on a CPU (the paper's GPU builds: 16-52 min per index); a subset suggests a day or more per index |
| EMVB | CPU, after PLAID's 8-bit index | HotpotQA 27 min (hardware not recorded); others not measured |
| LEMUR | one NVIDIA GPU for training | training 27 min / 33 min / 1 h 2 min on an A16, Glass graph 17 / 36 / 63 min on 32 cores |
| IGP | one NVIDIA GPU | 2 h 40 / 2 h 27 / 4 h 23 + 28 min on a V100 and 32 cores |
| GEM | one NVIDIA GPU, then CPU | k-means and codes 1.7 / 1.6 / 3.2 h on a GH200; graph 38 h / 30 h on 64 cores, 9.5 h on 192 |

Each folder's `REPRODUCE.md` has the exact commands, parameters and environments.

**Choosing how to get the baselines' indexes.** Per system and corpus, any of:
- `--download`: the indexes the paper measured, as fast as the download.
- From scratch on the benchmark machine: MARS, PLAID and EMVB on the CPU; LEMUR, IGP and GEM, as their `index.sh` builds them, on one NVIDIA GPU (for speed;
  LEMUR and GEM can also run on the CPU, untested at full scale: [`README.md`](../README.md#requirements)).
  PLAID's CPU build is the slow one.
- From scratch on a GPU, much faster for PLAID: `PLAID_ENV=<a CUDA environment> CUDA_VISIBLE_DEVICES=0
  baseline/plaid/index.sh DATASET` (`baseline/plaid/REPRODUCE.md`). The paper's PLAID indexes were built this way.
- On another machine (a GPU server, say): build there and copy `dataset/<d>/<system>/` to the benchmark machine;
  `index.sh` keeps an index that already exists.

## Measurement protocol (every experiment)

- **One process per (system, configuration)**, over all evaluation queries (LoTTE 2,931; HotpotQA 7,405 BEIR test;
  MS MARCO 6,980 dev.small), k = 100. A table cell's setting is the fastest one that reached its target on these
  queries in every repeat; Section 7.7 (`unseen`) checks selection on held-out queries instead, and Figure 7 fits and measures its
  models on them.
- **Lanes.** As the paper: all-SSD MARS one lane of one thread per physical core (48 x 1), hybrid and
  all-DRAM 96 x 1; the runs measured with hyperthreading off (Figures 1a and 5, Section 7.3, Table 4's all-DRAM
  Chimera-CPU row) switch it off for themselves (`SMT=switch` in `config.sh`; `SMT=keep` leaves it and only binds one
  thread per core).
- **Repeats are interleaved.** A repeat runs every process once; the next repeat starts one position later (Tables 6
  and 7 keep the paper's orders, described in their sections). Each report aggregates the repeats as the paper did
  for that item (median throughput except Figure 1b's mean, largest peak memory), and a cell counts as reaching its
  recall target only if every repeat does.
- **Memory** is the peak PSS of the process tree (`py/memrun.py`): a page shared by forked workers counts once.
- **MARS** runs bound to `$CPUS` and memory node `$MEMNODE`, as root (as measured). Before MARS reads SSD, the files
  it reads are rewritten (`refresh` in `sh/common.sh`; before every process, or once per repeat where the paper's run
  did so): the drives read freshly written data at a reproducible rate and slow down after sustained reads.
  **Baselines** run after the page cache is dropped.
- **One engine.** Every experiment runs the engine built by `mars/setup.sh`, including the studies: Section 7.3's
  counters and reduction variants (`--pmu-events`, `--reduce-passes`, `--dense-ids`) and Figure 7's replays
  (`--dump-shortlist`, `--dump-intervals`) are options of `mars_search`, off by default.

## Figure 1: CPU time per query and SSD bandwidth

`sh/figure1.sh`, `plans/figure1.tsv`, `py/figure1.py`: MS MARCO at Recall@100 >= 0.95. (a) CPU time per query and
stage with the index in DRAM and one query per core (hyperthreading off): LEMUR with 48 one-thread workers (its stage
timers: graph search, reranking), Chimera-CPU (RaBitQ-Library's AVX-512 kernels, dense arrays, document-ID order)
and MARS (AMX, partitioned reduction), each at its Figure 1a setting with `--profile`; the report groups MARS's and
Chimera-CPU's stages as the figure does (IVF search, merge, document-level filtering, reranking). (b) The read rate MARS's
all-DRAM throughput would need with every tier on SSD (its bytes per query and tier with every tier on SSD, times its
all-DRAM throughput), beside the drives' peak read rate (fio, 1 MiB O_DIRECT reads on every drive). Three repeats,
about 20 minutes with loading plus a 20 s fio read; needs fio, the `docorder-fastscan` variant (built on first use)
and, for LEMUR, its environment and index. Run on the paper's own outputs, it reproduces both
panels.

## Tables 2 and 3: storage and corpora

`sh/table2.sh`, `py/table2.py`: no runs. Table 2's storage for 128-dimensional embeddings (one FP32 vector per document:
documents x 512 bytes; one 8-bit vector per token: tokens x 128 bytes) and Table 3's corpora and query sets (documents,
tokens, evaluation queries, held-out sets 1 and 2), counted in the corpus files (document lengths and queries only).

## Table 4: throughput and peak DRAM by placement

`sh/table4.sh`, `plans/table4.tsv`, `py/table4.py`: Recall@100 >= 0.95 on the three corpora, for MARS all-DRAM
(`dram`, 96 x 1), hybrid (`hybrid`, 96 x 1) and all-SSD (`ssd`, 48 x 1), each with progressive reranking, and the five
in-memory baselines (LEMUR with every query in one batch, `F96`; EMVB, GEM, IGP, PLAID at the concurrency each cell was
measured at). Every cell runs its setting alone in its own process, so its peak memory is that setting's; Chimera-CPU's
two rows come from `chimera_cpu` and the report adds them when their results exist. Three repeats, about 2 hours of
queries plus loading (the baselines load for minutes each). Speedups are relative to LEMUR. Run on the paper's own
outputs, the report reproduces every cell.

## Chimera-CPU: Table 4's baseline rows

`sh/chimera_cpu.sh`, `plans/chimera_cpu.tsv`, `py/chimera_cpu.py`: the paper's CPU baseline, Chimera-CPU (the
`docorder-fastscan` variant with `search.sh` options `full8+rabitq+docorder+dense+nofill`), at each corpus's Recall@100 0.95
setting, in three blocks of three repeats:
- **dram**: every tier in DRAM, 96 lanes of one thread with hyperthreading on (as MARS's all-DRAM row), at Figure 5's
  settings (Section 7.1): Table 4's all-DRAM throughput (median) and peak memory (largest).
- **ssd**: every tier on SSD, 48 x 1, no page-mates, at Table 6's first-row settings (the same process): Table 4's
  all-SSD throughput (median at the 0.95 setting). The files are rewritten before every process.
- **mem**: the 0.95 setting alone in a fresh process: Table 4's all-SSD peak memory (largest).

27 processes, about 30 minutes with loading. The report prints Table 4's two Chimera-CPU rows (QPS, speedup over the
paper's LEMUR row, GiB) beside the paper's and writes `chimera_cpu.tsv`; run on the paper's own outputs, it reproduces
them exactly. Figure 1a's Chimera-CPU bar is measured by `figure1`.

## Figure 4: throughput-recall frontiers

`sh/figure4.sh`, `plans/figure4.tsv`, `py/figure4.py`: throughput against Recall@10 and Recall@100 (from 0.85) on the
three corpora, for MARS (all DRAM, hybrid, all SSD) and the five baselines. Each curve is a system's Pareto front over
its points; `plans/figure4.tsv` holds exactly the 387 points the paper's figure draws, each with the configuration it
was measured at, so the experiment reruns those. 52 processes per repeat; one repeat by default (most baseline points
are single runs; MARS's are medians of three: `--reps 3`); about 7 hours on the paper's machine. The report prints each
point beside the paper's and draws `figure4.pdf` with the paper's curves dashed. IGP's 9 four-bit points need that
index (`baseline/igp/index.sh DATASET --bits 4`).

## Table 5: throughput and relevance

`sh/table5.sh`, `plans/table5.tsv`, `py/table5.py`: per corpus, LEMUR (`F96`) at its fastest setting within 0.01 of
exact MaxSim's relevance, WARP on its own XTR encoder and index (`baseline/warp`, 96 one-thread workers), and all-SSD
MARS at the setting that matches or exceeds LEMUR's relevance. Relevance (Success@5 LoTTE, nDCG@10 HotpotQA, MRR@10
MS MARCO) is scored from the returned documents against the human labels (`py/relevance.py`). Three repeats; median
throughput, speedups over LEMUR. Run on the paper's own outputs, it reproduces every cell, relevance to the
fourth decimal.

## Figure 5: scoring kernels x reductions

`sh/figure5.sh`, `plans/figure5.tsv`, `py/figure5.py`: all-DRAM query time at each corpus's Recall@100 0.95 setting
(Figure 1a's) for three scoring kernels (AVX-512 as in Chimera-CPU: RaBitQ-Library's kernels on the `fastscan`
variant, `search.sh` option `rabitq`; VNNI, option `vnni`; AMX, MARS's) crossed with three reductions (the sorted-list
merge, `merge`; dense arrays indexed by document ID, `dense`; MARS's partitioned reduction, the default). Every run
has hyperthreading off and one lane of one thread per physical core (`percore`), `--profile`, no fill and full
eight-bit reranking, as the paper's run. Three rotated repeats of the nine processes per corpus, about an
hour with loading; the first run builds the `fastscan` variant. The report prints each bar's mean query time, its
merge time (the hatched part) and the speedup over AVX-512 with dense arrays, then Section 7.3's derived numbers
(AMX + partitioned over Chimera-CPU, the merge's share of query time with dense arrays, VNNI's throughput relative to
AMX), writes `figure5.tsv` and draws `figure5.pdf` when matplotlib is installed. Run on the paper's own outputs,
it reproduces every bar and every derived number.

## Section 7.3: merge profiling

`sh/merge_profile.sh`, `plans/merge_profile.tsv`, `py/merge_profile.py`: why the partitioned reduction is faster than
dense arrays, from hardware counters per merge. Figure 5's conditions with the AMX kernels and six reductions:
merge, dense, part (one pass), part2 (two passes: maxima, then sums), dense-id and dense-perm (dense arrays with
document IDs through an identity table or a random permutation). The `search.sh` options `pmu1`, `pmu2`, `twopass`,
`denseid` and `denseperm` select the counters (`mars_search --pmu-events`, which sums per-thread hardware counters over
every lane) and the variants (`--reduce-passes 2`, `--dense-ids identity|permuted`). Per corpus: three rotated timing repeats of the six (no counters); each arm once with
counter set 1 (L2, last-level cache and L1D read misses) and once with set 2 (dTLB walks, loads missing L2 and L3);
merge, dense and part on one core over 1,000 queries with both sets (`onelane`). Event encodings come from `perf list`
(else the paper machine's); the counters need perf_event access (MARS runs as root). About 1.5-2 hours.

The report prints, per corpus, the section's numbers beside the paper's: partitioned vs dense L2 and last-level cache
misses per merge, the dense merge's cycles with every lane vs one, permuted vs identity-table merge time, and one pass
vs two (merge time, L1D misses, throughput), and writes `merge_profile.tsv` with every arm's timing and counters. Run
on the paper's own outputs, it reproduces every counter, time and
ratio (22-30x fewer L2 and 43-82x fewer last-level cache misses).

## Table 6: techniques added one at a time

`sh/table6.sh`, `plans/table6.tsv`, `py/table6.py`: throughput with every tier on SSD as MARS's techniques are added
one at a time, relative to the first row, Chimera-CPU (the paper's CPU baseline: RaBitQ-Library's AVX-512 kernels,
dense arrays, documents and leaves in document-ID order, a fixed shortlist, no page-mates or missing-token fill,
full eight-bit reranking; `search.sh` config `ssd+full8+rabitq+docorder+dense+nopagemates+nofill`), at Recall@100 0.95 and
0.99 on the three corpora. Each later row adds one technique: AMX kernels and the partitioned reduction (MARS's CPU
execution, the `docorder` variant), similarity order (the final index), page-mates, missing-token fill, the adaptive
shortlist (C_shortlist in place of a fixed shortlist), and progressive reranking (placement `ssd`, the planes index);
until the last row MARS reranks from the full eight-bit residuals (`ssd+full8`). Every process runs one lane of
one thread per physical core (option `percore`: 48 x 1 on the paper's machine).

Every cell runs its frozen setting, the fastest setting of the paper's per-cell search that reached the target in all
three repeats (`plans/README.md`), so the cells keep the paper's settings rather than being searched again. One
process per row runs that row's two settings. As in the paper's run, each repeat first rewrites the files
of every index the rows read, then runs the rows once each, starting one row later than the previous repeat; the
report takes each cell's median. 21 processes per repeat, three repeats, about 1.5-2.5 hours with loading. The first
run builds the `docorder-fastscan` and `docorder` variants of each corpus's index. The report prints the table with the
paper's ratios under each row, flags any cell whose setting missed its target in a repeat, and writes `table6.tsv` and
`table6-rows.tex`. Run on the paper's own outputs, it reproduces the paper's Table 6 exactly (all 42 cells).

## Table 7: reranking in the hybrid

`sh/table7.sh`, `plans/table7.tsv`, `py/table7.py`: the hybrid (96 x 1) at Recall@100 >= 0.99: a fixed-length
shortlist with full eight-bit reranking (`hybrid+full8`), + the adaptive shortlist, + progressive reranking (`hybrid`), each
at its frozen setting. Per repeat the files are rewritten once and the rows run in order (reversed every second
repeat), as the paper's run. The report prints SSD MB per query (mean) and throughput (median), and the
section's changes (adaptive vs fixed, progressive vs adaptive). About 30 minutes. Run on the paper's own outputs, it
reproduces every cell.

## Figure 6: uncertainty-guided reranking in the hybrid by drive count

`sh/figure6.sh`, `plans/figure6.tsv`, `py/figure6.py`: the hybrid (96 x 1) at each corpus's Recall@100 0.99 settings
(Table 7's) with the index striped over the first 1-6 drives (`mars/index.sh DATASET --drives N` builds the copies of the
final index and its planes; `search.sh` option `drives<N>`), for a fixed shortlist with full eight-bit residuals
(`hybrid+full8`) and MARS (`hybrid`); per repeat the drive counts rotate and each copy's files are rewritten before its runs;
three repeats, as the paper's run. Plus MARS's setting with every tier in DRAM (`dram`): the
figure's dash-dotted line. The report prints both arms by drive count, MARS's speedup over the fixed shortlist, and
where MARS reaches 95% of its six-drive throughput (the figure's shading). The drive part needs six drives in `DRIVES`
and about 750 GB per corpus for the copies (shared with `figure8`). Run on the paper's own outputs,
it reproduces every point.

## Figure 7: error models on held-out queries

`sh/figure7.sh`, `plans/figure7.tsv` (and `reference/figure7.tsv`, the figure's data), `py/figure7.py`, `py/em25.py`:
the shared-winner error model against independent and fully correlated token errors, for both read decisions, at each
corpus's all-DRAM 0.95 setting. Held-out set 1 then set 2 as one query file; two replays per corpus, one query at a
time (`--dump-shortlist`: every refined candidate reranked at eight bits with its refinement score and V as the deployed
shortlist computes it; `--dump-intervals`: the deployed shortlist's high-plane winners and scores), with the VNNI kernels
as the paper's replay. `py/em25.py` (the paper's analysis, unchanged) fits scales and settings on set 1 and reports
set 2; `py/figure7.py` turns its outputs into the figure's numbers (coverage at 99% overall and by quartile; extra
documents at matched recall). The shortlist replay takes 40-55 min per corpus at 24 threads. Run on the paper's own
outputs, the report writes the paper's data file byte for byte.

## Section 7.7: unseen queries

`sh/unseen.sh`, `plans/unseen.tsv`, `py/unseen.py`: all-SSD MARS at the settings selected on held-out set 1 for
Recall@100 0.95 and 0.98 (the fastest setting whose set-1 recall exceeds the target by two standard errors), measured on
held-out set 2 (`QSET=heldout2`). Three processes per corpus (both settings each, rotated, on freshly rewritten files);
the report prints set-2 Recall@100 and flags a missed target. Run on the paper's own outputs, it reproduces
the section's numbers, including HotpotQA's miss at 0.98.

## Figure 8: drive scaling, tail latency under load, single-query latency

`sh/figure8.sh`, `plans/figure8.tsv`, `py/figure8.py`, one part per panel of Section 7.8 (`PARTS` picks them):
- `drives` (left): all-SSD MARS (48 x 1) at each corpus's Recall@100 0.99 setting (Table 6's) over the first 1-6 drives;
  per repeat the drive counts rotate and each copy's files are rewritten before its run; three repeats; the
  report prints the speedup over one drive. Needs the drive copies (as `figure6`).
- `load` (middle): all-SSD MARS at the 0.95 setting: the closed loop (48 queries always in flight, "full" load) and the
  open loop at 50% and 80% of its measured throughput (`search.sh` option `open<R>`; `mars_search --arrival-qps` with
  `--arrival-window-s`; 20 s of warm-up arrivals, a 60 s window, at most 60 s of drain); p99 of the latency from arrival
  over the window's arrivals, including the wait for a free lane. Three repeats each, the open loop seeded by the
  repeat; medians. About 30 minutes per corpus.
- `cores` (right): one query at a time, every tier in DRAM (full eight-bit reranking, the all-DRAM 0.95 setting), on
  1-32 threads each on its own physical core (`single<T>`), over 2,000 queries, two repeats; the mean per-query time.

Run on the paper's own outputs, the report reproduces every point of all three panels.

## Index size and construction cost: Table 8 and Section 7.10

`sh/table8.sh`, `reference/table8.tsv`, `py/table8.py`: per corpus, the paper's index configuration
(`mars/build.json`) built from scratch from the raw embeddings (`mars_build --onepass`, the token assignment rereading
the embeddings, as measured) over the drives in `DRIVES`, from a cold page cache, then split into the two residual
planes (`mars_bundle planes`). Both steps run under GNU time (`TIME`, default `/usr/bin/time`) for wall time and peak
resident memory; the sizes come from the planes index's manifest: router (the int8 and RaBitQ routers), filter (IVF
leaves, flat records, IVF lookup), rerank (the two planes), total (every file but the full eight-bit residual and the
stored orders). The built copies are deleted afterwards (`KEEP=1` keeps them under `$ROOT/tmp/table8`).

One build per corpus, as the paper: about 15 minutes on the paper's machine, with up to 200 GB on the drives at a
time. A build from scratch can order documents differently from the paper's index (its kNN graph is built in
parallel); sizes and times do not depend on it. The report prints the table beside the paper's values and writes
`table8.tsv`. Run on the paper's own outputs, it reproduces every build and planes number
and every size.
