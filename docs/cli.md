# Command reference

Every option of MARS's four programs on one page, with its default. The pages linked in each section explain when and
why to use them; each program also prints its options with `--help`.

## mars_build

```
mars_build DATA DOCLENS OUT [--threads N] [--config FILE] [--shard-root DIR ...] [--print-config]
```

| Option | Default | Meaning |
|---|---|---|
| `DATA` | | token embeddings: `emb.f16.bin`, `emb.bin` or `emb.npy` ([Input data](data.md)) |
| `DOCLENS` | | `doclens.bin`: each document's token count |
| `OUT` | | the index directory to create (an existing index is not overwritten) |
| `--threads N` | all CPUs | build threads |
| `--config FILE` | | JSON overrides of the built-in configuration |
| `--shard-root DIR` | | one per drive, two or more: stripe the tier files over them |
| `--print-config` | | print the configuration for this corpus and exit |

Details: [Building an index](building.md).

## mars_tune

```
mars_tune INDEX QUERIES GT [options]
```

| Option | Default | Meaning |
|---|---|---|
| `--targets LIST` | `0.90:0.99:0.01` | recall targets: a comma list or `FROM:TO:STEP` |
| `--margin M` | 0.005 | required training recall: T + min(M, (1 - T) / 10) |
| `--repeats N` | 3 | extra interleaved measurements of close finalists |
| `--gamma G\|fit` | the index's, else `fit` | the adaptive shortlist's error scale |
| `--no-write` | | do not write `INDEX/tuning.json` |
| `--out FILE` | | also write the chosen settings as a plan |
| `--k N` | 100 | Recall@k and results per query |
| `--tiers I,F,R` | `ram,ssd,ssd` | placement, as `mars_search` |
| `--threads N`, `--lanes N` | all CPUs, 1 | execution, as `mars_search` |
| `--kernels K`, `--device D` | `auto`, `auto` | as `mars_search` |
| `--queries N`, `--first Q` | all, 0 | the training queries: a slice of the query file |
| `--query-ids FILE` | | the training queries: these ids |

Details: [Tuning](tuning.md).

## mars_search

```
mars_search INDEX QUERIES [options]
```

| Group | Option | Default | Meaning |
|---|---|---|---|
| search | `--target T` | | the tuned setting for Recall@k >= T (from `INDEX/tuning.json`) |
| | `--nprobe N` | 96 | n_probe: IVF leaves probed per query token |
| | `--k-doc N` | 1,800 | K_doc: candidates for document-level filtering |
| | `--c-shortlist C` | 0.975 | C_shortlist: the adaptive shortlist's confidence, in (0.5, 1) |
| | `--plan FILE` | | several settings, `NAME N_PROBE K_DOC [C_SHORTLIST]` per line |
| | `--k N` | 100 | results per query |
| placement | `--tiers I,F,R` | `ram,ssd,ssd` | `ram` or `ssd` for the IVF, flat and residual tiers |
| execution | `--threads N` | all CPUs | worker threads |
| | `--lanes N` | 1 | queries in flight |
| | `--kernels K` | `auto` | `auto`, `amx`, `vnni`, `avx512` or `scalar` |
| | `--device D` | `auto` | `auto`, `i7i`, `generic` or a file of `MARS_*` settings |
| measurement | `--queries N`, `--first Q` | all, 0 | a slice of the query file |
| | `--query-ids FILE` | | these query ids instead |
| | `--passes N` | 1 | repeat every setting |
| | `--warmup N` | 0 | unmeasured queries first (at least `--lanes`) |
| | `--arrival-qps X` | | open loop: Poisson arrivals at X per second |
| | `--arrival-window-s W` | | the open loop's measurement window |
| | `--arrival-warmup-s S` | 0 | arrivals before the window |
| | `--drain-timeout-s D` | 60 | how long arrived queries may run after the window |
| | `--arrival-seed N` | 1 | the arrival schedule's seed |
| output | `--profile` | | detailed stage timing in each row |
| | `--trace` | | each query's shortlist in its row |
| | `--print-config` | | print the effective configuration and exit |

Details: [Searching](searching.md).

## mars_bundle

```
mars_bundle info INDEX
mars_bundle verify INDEX [--require-hashes]
```

`info` prints the index's shape, files and served tier layouts; `verify` recomputes every file's CRC32C and compares
it with the manifest (`--require-hashes` also fails on a file without a recorded hash). Details:
[Building an index](building.md#checking-an-index).

## tools/summarize.py

```
python3 tools/summarize.py GT OUT...
```

One row per setting of each `mars_search` output: throughput, p50 and p95 latency, Recall@10 and Recall@100 against
the ground truth `GT`, reads and megabytes per query, each stage's mean time, and the drive rates. Details:
[Searching](searching.md#output).
