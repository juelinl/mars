# Command-line tools

Build the tools from the source checkout with `./build.sh`. The script uses CMake and Ninja,
runs the test suite, and writes the programs to `build/`. Run `mars_build --help`,
`mars_tune --help`, or `mars_search --help` for command usage.
[Hardware and toolchain requirements](getting-started.md#install).

## Input files

Binary values are little-endian and arrays are in row-major order. Document and query IDs are
zero-based positions in the corresponding input files.

| File | Layout |
| --- | --- |
| `emb.npy` | A C-order `(N, D)` NumPy array of float16 or float32 token embeddings in document order. Use this format when the token count exceeds the raw format's `int32` limit. |
| `emb.f16.bin` or `emb.bin` | Two `int32` values, `N` tokens and dimension `D`, followed by `N × D` float16 or float32 values, respectively. |
| `doclens.bin` | An `int32` document count `M`, followed by `M` positive `int32` token counts that sum to `N`. |
| `queries.bin` | Three `int32` values, query count `Q`, token count `L` (16, 32 or 64), and dimension `D`, followed by `Q × L × D` float32 values. |
| `gt.tsv` | Whitespace-delimited `query_id document_id rank` rows, without a header. Give at least the exact MaxSim top `k` per tuning query. For Recall@100 in the summary, include the exact top 100 for the evaluated queries. |
| `train.ids` and `heldout.ids` | Disjoint lists of query IDs, one per line. Sample both from queries representative of your workload. |

## Build, tune, and benchmark

With the input files ready, run these commands on a machine that can hold the example index in
DRAM. The sample run uses `k=100` throughout. To measure hybrid search, use `--tiers ram,ram,ssd`
for both tuning and search. [Index placement](concepts.md#index-placement).

```bash
./build.sh
build/mars_build emb.npy doclens.bin index
build/mars_tune index queries.bin gt.tsv --query-ids train.ids --tiers ram,ram,ram --k 100
build/mars_search index queries.bin --query-ids heldout.ids --tiers ram,ram,ram \
    --k 100 --target 0.95 > run.out
python3 tools/summarize.py gt.tsv run.out
```

The target search uses a reachable setting from tuning. To run a first benchmark with the
defaults, omit `--target`. The output includes JSON records for individual queries and summary
lines for the run. Keep the complete stdout file for `tools/summarize.py`, which reports throughput,
p50 and p95 latency, Recall@10, Recall@100, and I/O metrics.
[Output fields](../.agents/searching.md#output).

## mars_build

```text
mars_build DATA DOCLENS OUT [options]
```

Creates a new index directory. Use `--threads N` to set the build thread count, `--config FILE`
to supply JSON overrides, or `--print-config` to inspect the effective configuration. To spread
the index over several drives without a RAID volume, pass `--shard-root DIR` once per drive (two or more drives). [Several drives](concepts.md#several-drives) ·
[Build configuration](../.agents/building.md#configuration).

## mars_tune

```text
mars_tune INDEX QUERIES GT [options]
```

Finds the fastest tested setting that meets each recall target on the tuning queries. Use the
same `--tiers`, `--k`, `--threads`, `--lanes`, and kernel selection as your search run.

| Option | Behavior |
| --- | --- |
| `--targets LIST` | A comma-separated list or `FROM:TO:STEP`. Defaults to `0.90:0.99:0.01`. |
| `--query-ids FILE` | Tune on the listed query IDs. |
| `--out FILE` | Export reachable settings as a plan for `mars_search --plan`. |
| `--no-write` | Skip saving the run's settings to `INDEX/tuning.json`. |

The tuner reports unreachable targets. Tune again with representative queries or choose a
reachable target where appropriate.
[Full tuning reference](../.agents/cli.md#mars_tune).

## mars_search

```text
mars_search INDEX QUERIES [options]
```

| Option | Default | Behavior |
| --- | --- | --- |
| `--target T` | — | Use a reachable tuned setting for at least `T` with matching tiers, `k`, and query token count. |
| `--nprobe N`, `--k-doc N`, `--c-shortlist C` | `96`, `1800`, `0.975` | Set the three search parameters manually. |
| `--k N` | `100` | Number of results per query. |
| `--tiers I,F,R` | `ram,ram,ssd` | Set `ram` or `ssd` for the IVF, flat, and residual tiers, in that order. |
| `--threads N`, `--lanes N` | All available CPUs, `1` | Set the worker count and concurrent queries. |
| `--query-ids FILE` | All queries | Search the listed query IDs. |
| `--profile` | Off | Add detailed timing for each search stage. |

Use one search mode per run. Available modes are a recall target, manual settings, or a plan
file containing several settings. [Full search reference](../.agents/cli.md#mars_search).

## mars_bundle

```text
mars_bundle info INDEX
mars_bundle verify INDEX [--require-hashes]
```

`info` prints the index dimensions, file list, and served layouts. `verify` recomputes recorded
CRC32C checksums and checks file sizes. Use `--require-hashes` to require a recorded checksum for
every file.
