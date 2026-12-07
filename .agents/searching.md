# Searching

`mars_search` loads an index, runs a file of queries through it, and prints one JSON row per query with its results,
its latency and what it read. It is both the way to serve a batch of queries and the way to measure MARS: the
options say which search setting to run, where each tier lives, how the work is spread over threads, and what to
measure.

```
mars_search INDEX QUERIES [options]
```

`QUERIES` is a query file in the `queries.bin` format ([Input data](data.md)); each query must have 16, 32 or 64 tokens of the
index's dimension. `mars_search --help` lists every option. The sections below follow its groups.

## The search setting

Three numbers trade recall for speed ([Concepts](concepts.md#three-stages) describes what each controls). Most users
should not set them by hand: run [`mars_tune`](tuning.md) once per placement, and then pass a recall target.

| Option | Default | Meaning |
|---|---|---|
| `--target T` | | run the setting `mars_tune` found fastest for Recall@k of at least T, for these `--tiers`, `--k` and the queries' length (read from `INDEX/tuning.json`); excludes the three options below and `--plan` |
| `--nprobe N` | 96 | n_probe: IVF leaves probed per query token |
| `--k-doc N` | 1,800 | K_doc: candidates kept after the IVF scan for document-level filtering |
| `--c-shortlist C` | 0.975 | C_shortlist, the adaptive shortlist's confidence, in (0.5, 1) |
| `--plan FILE` | | several settings, one per line, each run over every query in turn |
| `--k N` | 100 | results per query |

With `--target`, `mars_search` prints a `[TUNED]` line naming the setting it picked, and fails with the list of tuned
targets if none reaches T. When no setting was tuned for the exact target, it takes the fastest one tuned for a
higher target.

A **plan** file runs several settings in one process, which keeps the index loaded and the comparison fair. Each line
is `NAME N_PROBE K_DOC [C_SHORTLIST]`; an omitted fourth column takes `--c-shortlist`, and lines starting with `#`
are comments:

```
# NAME            N_PROBE  K_DOC  C_SHORTLIST
n32-k1800-c955    32       1800   0.955
n64-k2400-c975    64       2400   0.975
```

`mars_tune --out FILE` writes its chosen settings as a plan, one row `tT` per target.

**Fixed rules.** A few parameters are constants, the values every run of the paper used, because tuning them gained
nothing that the three knobs above could not:

| Rule | Value | What it does |
|---|---|---|
| C_low | 0.99 | progressive reranking skips a document's low plane only when the skip is right with probability at least 0.99 |
| top m | 10 | the first 10 results are in exact eight-bit order; the rest of the top k are ordered by the high plane |
| router probes | clamp(n_probe, 32, 256) | coarse clusters the router searches per query token |
| missing-token fill | 0.5 x mean | the score a candidate gets for a query token that no probed leaf matched |
| gamma | fitted, else 0.23 | the adaptive shortlist's error scale: from `INDEX/tuning.json` when `mars_tune` fitted it ([Tuning](tuning.md#gamma)) |

## Placement

| Option | Default | Meaning |
|---|---|---|
| `--tiers I,F,R` | `ram,ram,ssd` | where the IVF, flat and residual tiers live: `ram` (loaded into DRAM at start-up) or `ssd` (read with O_DIRECT during each query) |

The three placements of the paper are `ram,ram,ram` (all DRAM), `ram,ram,ssd` (hybrid) and `ssd,ssd,ssd` (all SSD);
[Tuning](tuning.md#choose-a-placement) compares them. A tier on SSD needs a file system that supports O_DIRECT, such as
ext4 or XFS on a local NVMe drive.

## Execution

| Option | Default | Meaning |
|---|---|---|
| `--threads N` | every CPU the process may use | worker threads |
| `--lanes N` | 1 | queries in flight; each lane runs one query at a time on threads / lanes threads |
| `--kernels K` | `auto` | the scoring kernels: `auto`, `amx`, `vnni`, `avx512` or `scalar` |
| `--device D` | `auto` | how SSD reads are sized and merged: `auto`, `i7i`, `generic`, or a file of settings |

**Threads and lanes.** For throughput, run one lane per thread so that queries never wait for each other's threads:
the paper used one lane per hardware thread with the tiers in DRAM or hybrid, and one lane per physical core with every
tier on SSD (where the drives, not the cores, are the limit). For the lowest latency of a single query, use one lane
with many threads. Bind the process to the cores and the memory of one socket with `numactl`; a search that spreads
its memory over two sockets runs slower and less predictably.

**Kernels.** `auto` chooses, per scoring step, the fastest kernel the CPU supports: AMX-INT8 if present, else AVX-512
VNNI, else plain AVX-512, and prints the choice in a `[KERNELS]` line. AMX and VNNI return the same documents, with
one exception: in the hybrid placement, progressive reranking's high-plane pass uses an int8 query only with AMX. The
plain AVX-512 kernels refine with lookup tables of the query, a different quantization, so their results differ
slightly. Asking for a kernel the CPU cannot run fails before the first query.

**Device.** The device profile sets how reads from SSD are aligned and merged; it changes the bytes read, never the
results. `generic` takes the read granularity from the file system and merges reads whose pages touch. `i7i` is the
profile of the AWS i7i instances the paper ran on, whose drives have 4 KiB physical sectors: every read is 4 KiB aligned,
and files and buffers are registered with io_uring. `auto` picks `i7i` on those instances and `generic` elsewhere. A
file of `MARS_*` `KEY=VALUE` lines (e.g. `MARS_DIRECT_ALIGN=4096`, `MARS_URING_DEPTH=256`) sets these parameters
directly; `cpp/config/settings.hpp` documents the keys.

## Measurement

| Option | Default | Meaning |
|---|---|---|
| `--queries N`, `--first Q` | all, 0 | run N queries starting at query Q |
| `--query-ids FILE` | | run these query ids instead (one per line) |
| `--passes N` | 1 | run every setting N times |
| `--warmup N` | 0 | before the first pass, run the first N queries at the first setting without measuring them |
| `--arrival-qps X` | | open loop: queries arrive as a Poisson process at X per second |
| `--arrival-window-s W` | | the open loop's measurement window, in seconds (required with `--arrival-qps`) |
| `--arrival-warmup-s S` | 0 | arrivals before the window |
| `--drain-timeout-s D` | 60 | after the window, how long arrived queries may still run |
| `--arrival-seed N` | 1 | the arrival schedule's seed |

**Closed loop.** By default every lane takes the next query as soon as it finishes the last one, which measures the
highest throughput. A fresh process pays for page faults, cold caches and the first reads of each drive, so pass
`--warmup` (at least `--lanes`; the paper used 500 at 96 lanes) to keep that cost out of the numbers.

**Open loop.** To measure latency under a given load, `--arrival-qps X --arrival-window-s W` draws one Poisson
schedule of arrivals at X queries per second, cycling through the query file, and runs it in the lanes; a query's
latency counts from its arrival, so it includes the time it waited for a free lane. Only arrivals inside the window
are measured. Queries that have not started when the drain timeout runs out are reported as censored, without
results.

## Output

`mars_search` writes its summary lines and the JSON rows to standard output, and errors and warnings to standard
error; `tools/summarize.py` reads the whole output, so keep it in one file (`> run.out`).

The summary lines say what was loaded (`>>>` lines, `[LOAD]`, `[LOAD-STEPS]`), how the run is configured (`[CONFIG]`
as JSON, `[THREADS]`, `[KERNELS]`), and, per setting and pass, the throughput (`[RUN]`, with `qps=`), what the drives
served (`[DISK]`: GB read, GB/s, read requests and 4 KiB pages per second, mean request size) and the io_uring
counters (`[URING]`).

Each query row holds the query id and the setting (`config`, `nprobe`, `k_doc`, `c_shortlist`, `c_low`), the
placement and execution (`tiers`, `threads`, `lanes`), the query's time (`latency_ms`), each stage's time under
`stages`, the documents and bytes it read, and `ids`, the top k in rank order. The stages are `query_prep`,
`ivf_route` and `ivf_scan` (the IVF search), `merge`, `doc_filter` (document-level filtering) and `rerank`.
[File formats](formats.md#search-output) lists every field.

`tools/summarize.py` turns an output into one row per setting, with the throughput, the p50 and p95 latency,
Recall@10 and Recall@100 against a ground truth, reads and megabytes per query, each stage's mean time, and the drive
rates:

```bash
python3 tools/summarize.py gt.tsv run.out
```

**Profiles and traces.** `--profile` adds detailed timing to each stage (its reads, bytes and per-step times), which
shows where a setting spends its time. `--trace` adds each query's shortlist
(`shortlist_ids`). `--print-config` prints the effective configuration, after the device profile and the options are
applied, and exits.

## Examples

The paper's runs used its server, an AWS i7i.metal-24xl instance with a 48-core (96-thread) Intel Xeon Platinum 8559C,
768 GiB of DRAM and six 3.75 TB NVMe drives, and reported the median throughput of three runs:

```bash
P=my.plan; Q=queries.bin
# all DRAM: 96 lanes of one thread
numactl --physcpubind=0-95 --membind=0 build/mars_search index $Q --tiers ram,ram,ram \
    --threads 96 --lanes 96 --plan $P --warmup 500
# hybrid: residual planes on SSD
numactl --physcpubind=0-95 --membind=0 build/mars_search index $Q --tiers ram,ram,ssd \
    --threads 96 --lanes 96 --plan $P --warmup 500
# all SSD: one lane per physical core
numactl --physcpubind=0-47 --membind=0 build/mars_search index $Q --tiers ssd,ssd,ssd \
    --threads 48 --lanes 48 --plan $P --warmup 500
```

The CPU numbering above assumes that CPUs 0 to 47 are distinct physical cores and 48 to 95 their second hardware
threads; check yours with `lscpu -e`.
