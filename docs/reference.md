# Command reference

Each program prints all of its options with `--help`. These are the ones most runs need.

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

## Examples

[`examples/`](../examples/) holds programs that use MARS only through its C++ library (`include/mars/`), as your own
code would; `./build.sh` builds them next to the tools.

- `example_search INDEX QUERIES [TARGET]` ([`examples/search.cpp`](../examples/search.cpp)) opens an index in the
  hybrid placement, searches a query file at a recall target or at the default knobs, and prints each query's best
  documents with their scores.
