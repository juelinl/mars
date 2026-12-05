# Command-line tools

The programs `./build.sh` builds into `build/`: the same engine as the library, for building, tuning and benchmarking
without writing code. Each prints all of its options with `--help`; these are the ones most runs need.

```bash
./build.sh                                                         # builds into build/ and runs the tests
build/mars_build emb.f16.bin doclens.bin index                     # build the index
build/mars_tune index queries.bin gt.tsv --query-ids train.ids     # find the fastest settings
build/mars_search index queries.bin --query-ids test.ids --target 0.95 > run.out
python3 tools/summarize.py gt.tsv run.out                          # throughput, latency, recall
```

## Input files

| File | Contents |
|---|---|
| `emb.f16.bin` | the token embeddings: `int32 N`, `int32 D`, then `N x D` float16 (or `emb.bin` with float32, or an `.npy` array) |
| `doclens.bin` | `int32 M`, then each document's token count (`M` int32 values summing to `N`) |
| `queries.bin` | `int32 Q`, `int32 32`, `int32 D`, then `Q x 32 x D` float32: 32 tokens per query |
| `gt.tsv` | for tuning and checking recall: `query document rank` per line, each query's exact top 100 |
| `train.ids`, `test.ids` | query ids, one per line: tune on a random sample, check on others |

## mars_build

```
mars_build DATA DOCLENS OUT [--threads N] [--shard-root DIR ...]
```

Builds an index directory `OUT` from the embeddings and document lengths. `--shard-root` (one per drive, two or more)
stripes the index over several drives.

## mars_tune

```
mars_tune INDEX QUERIES GT [--query-ids FILE] [--tiers I,F,R] [--threads N] [--lanes N]
```

Finds the fastest setting for each recall target (`--targets`, default 0.90 to 0.99) and stores them in the index.
Tune with the placement, threads and lanes you will search with.

## mars_search

```
mars_search INDEX QUERIES [--target T] [--tiers I,F,R] [--threads N] [--lanes N] [--query-ids FILE]
```

| Option | Default | Meaning |
|---|---|---|
| `--target T` | | use the tuned setting for Recall@k >= T |
| `--k N` | 100 | results per query |
| `--tiers I,F,R` | `ram,ram,ssd` | where the IVF, flat and residual parts live: `ram` or `ssd` each |
| `--threads N` | all CPUs | worker threads |
| `--lanes N` | 1 | queries run at once |
| `--query-ids FILE` | all | search only these queries |
| `--nprobe`, `--k-doc`, `--c-shortlist` | 96, 1800, 0.975 | the setting by hand, instead of `--target` |

It prints one JSON line per query (its ids and timings) and a summary line per run.

## Other tools

- `mars_bundle info INDEX` prints an index's shape and files; `mars_bundle verify INDEX` checks every file's checksum.
- `python3 tools/summarize.py GT OUT` reports throughput, latency and recall for a `mars_search` output.

