# Data formats

The files MARS reads and writes. The inputs (token embeddings, document lengths, queries, ground truth) are described
in [Input data](data.md). All binary files are little endian.

## Index bundle

`mars_build` writes an index as a bundle: a directory with a manifest and one file per tier
(`cpp/storage/bundle.hpp`):

```
BUNDLE/
  manifest.json
  rotation.bin                         the random rotation (and the index's dimensions)
  documents.bin                        document lengths (the doclens format)
  router/leaves.sq8.bin                int8 router over the IVF leaves (tier router_leaves)
  base/ivf/1bit.<layout>.bin           one-bit codes of every token, grouped by IVF leaf (tier ivf)
  base/flat/1bit.<layout>.bin          one-bit records of every document's tokens (tier flat)
  base/residual/8bit-{hi,lo}.<layout>.bin
                                       the eight-bit residual's high and low four-bit planes (tiers residual_hi,
                                       residual_lo), which progressive reranking reads
  orders/doc.<name>.u32                the document placement order the bundle is laid out in (uint32 per file
                                       position: the document id; no tier, search ignores it)
  orders/ivf.<name>.u32                the IVF leaf order (uint32 per position: the leaf)
```

`manifest.json` holds:
- `format` (`chimera-bundle/3`; readers refuse other formats), `bundle_id`, `generation`;
- the shape: `dim`, `padded_dim`, `tokens`, `documents`, `partitions` (IVF leaves);
- `files`: every file with its `kind`, `bits`, `layout`, `page_bytes`, `bytes` and `crc32c`;
- `tiers`: per tier its `layouts` (layout name to file) and the layout it `serve`s by default;
- `build`: when and how it was built (the command, the full configuration, each build stage's time and memory, and
  `orders`: the files of the two orders it was laid out in).

Opening a bundle checks every file's existence, size and magic; `mars_bundle verify` also recomputes the CRC32C
hashes, so two builds can be compared file by file through their manifests.

**Layout names** say how a tier's records are arranged on 4 KiB pages (`mars_build` writes these only):
- IVF `leaf-ordered-aligned-nofactor`: leaves in the placement order; a leaf moves to the next page whenever that
  makes it touch fewer pages; no per-token factors (for normalized tokens the one-bit estimator's factor is nearly
  constant).
- Flat `8-aligned-nofactor-ordered`: sign codes in 8-token token-major groups, documents in the placement order,
  no factors.
- Residual planes `grouped-ordered`: documents in the placement order, back to back; a document moves to a fresh
  page only when it would otherwise touch one page more than it needs.

**Striped files.** When the index is built with shard roots (one folder per drive), each tier file is striped over
them (MARS's own RAID 0): the bundle holds a text sidecar `PATH.stripes` (`cpp/io/striped_file.hpp`) with the line
`stripe <bytes>` (the stripe unit, 512 KiB) followed by one shard path per line; unit `u` of the file lies in shard
`u mod n`. Without shard roots (one drive), the tier files are plain files in the bundle; `mars_build` stripes over
two or more shard roots only.

**Residual files** (`cpp/search/stages/rerank/residual_format.hpp`) start with an 8-byte magic and an
88-byte header recording the shape and the hashes of the index's one-bit codes, document mapping and rotation, so a
residual file opens only against the index it was built for. Version 2 uses 4 KiB pages (layout 3, grouped);
version 3 holds codes only (the low plane, whose scales are the high plane's divided by 16). The identity hashes are
taken over 64-bit token positions (token ids and document offsets are 64-bit throughout,
`cpp/core/token_types.hpp`), so indexes built by earlier engines, which hashed 32-bit arrays, do not
open: rebuild them. Within a document, all tokens' codes come first, then their float scales.
The high plane keeps each code's top four bits with 16 times the eight-bit scale, so the four-bit kernels score it as
the eight-bit score with every low four-bit value at its midpoint; the eight-bit record is rebuilt exactly from both
planes.

**IVF files** (`cpp/storage/persisted_ivf.hpp`) start with the magic `CHIVF003` and a 128-byte header (version 5:
the shape, the index identity, the data region, and the payload format, which is fixed: no factors, int32 document
IDs, page-aligned leaves), then the leaf table (per leaf: file offset, token count and payload bytes, CRC32C), then
the payloads from the first page boundary on. A leaf's payload is its one-bit codes in 32-token FastScan batches,
then its document IDs (int32, ascending, padding -1). Earlier engines also wrote versions 3 and 4 and other payload
formats (fp32 or fp16 factors, delta-coded IDs); this engine refuses them: rebuild such an index.

**Historical names.** The on-disk names (`chimera-bundle/3`, `CHIVF003`) come from MARS's research prototype and
are kept so that existing indexes and the published dataset backups stay readable.

## Build configuration and placement orders

`mars_build` builds with the paper's configuration (`cpp/construction/build_config.hpp`), overridden by
`--config FILE`; `--print-config` prints every key with its value. The placement orders are two files of uint32: the
document order (one entry per document) and the IVF leaf order (one per leaf). Every index stores the two it was laid out in (`orders/` above): a build computes them, or takes given ones
(`doc_order`, `ivf_order`); a build at an index's own orders rebuilds it byte for byte. The computed document order
varies from build to build (the kNN graph's threads race), so two builds from the same inputs can place documents
differently. Identity orders of the same lengths lay an index out in document-ID order
instead of similarity order.

## Plans

A plan (`mars_search --plan FILE`) lists the settings one search process runs, one per line, each over every query
in turn: `NAME N_PROBE K_DOC C_SHORTLIST`, where `N_PROBE` is the IVF leaves probed per query token,
`K_DOC` the candidates refined with one-bit records, and `C_SHORTLIST` the adaptive shortlist's confidence (a
decimal, e.g. `0.955`; optional, default `--c-shortlist`). Names use letters, digits, `_`, `-` and `.`, e.g.
`n32-k1800-c955`; `mars_tune --out` names its rows `tT` after the target (`t0.95`).

## Tuning file

`mars_tune` writes `tuning.json` into the index directory, and `mars_search` reads it: the gamma for every search of
the index, and with `--target T` the tuned setting. One JSON object:

| Field | Meaning |
|---|---|
| `format` | `mars-tuning-1` |
| `gamma` | the fitted gamma of the adaptive shortlist (0: none fitted; `mars_search` then uses 0.23) |
| `gamma_fit` | the fit and its check, as `[GAMMA]` printed it |
| `entries` | one per placement, k and query length that was tuned (a new run for the same `tiers`, `k` and `query_tokens` replaces its entry) |

Each entry: `tiers` (e.g. `"ram,ram,ssd"`), `k`, `query_tokens` (16, 32 or 64; files without it hold 32-token entries), `gamma` (the gamma its settings were tuned with), `margin` (`--margin`),
`queries` (training queries), `threads`, `lanes` and `kernels` (the execution the speed was measured in), and
`settings`, one per reachable target: `target`, `required` (target + min(margin, (1 - target) / 10)), `nprobe`, `k_doc`, `c_shortlist`, and
the training `recall` and `qps`. `mars_search --target T` runs, from the entry of its queries' length, the setting with
the highest `qps` among those with `target >= T`, with the entry's gamma.

```json
{"format": "mars-tuning-1",
 "gamma": 0.247604,
 "gamma_fit": "queries=500 fit=250 check=250 slope=0.226079 s0=0.0559782 gamma=0.247604 | check: sd 1.01 ...",
 "entries": [
  {"tiers": "ram,ram,ram", "k": 100, "gamma": 0.247604, "margin": 0.005, "queries": 1000, "threads": 24,
   "lanes": 24, "kernels": "auto",
   "settings": [
    {"target": 0.9, "required": 0.905, "nprobe": 33, "k_doc": 1000, "c_shortlist": 0.9, "recall": 0.9058, "qps": 816.2},
    {"target": 0.95, "required": 0.955, "nprobe": 42, "k_doc": 2000, "c_shortlist": 0.95, "recall": 0.9554, "qps": 501.1}]}]}
```

## Search output

`mars_search` writes its lines to standard output (errors and warnings go to standard error):
- `>>>` lines: what was loaded (bundle, router, resident tiers, rerank mode);
- `[CONFIG]` (the run's settings as JSON), `[THREADS]`, `[KERNELS]` (the kernels chosen and available), `[LOAD]` and
  `[LOAD-STEPS]` (load time and memory), `[WARMUP]`;
- per setting and pass: `[RUN]` (queries, lanes, wall time, `qps`), `[DISK]` (what the drives served during the pass:
  GB read, GB/s, read requests/s, 4 KiB pages/s, mean request size, per-drive min/max GB/s), `[URING]` (io_uring
  counters);
- with `--target`, `[TUNED]`: the setting taken from `tuning.json`;
- one JSON row per query and setting: `query`, `pass`, `mode`, `config` (the setting's name), the setting (`nprobe`,
  `k_doc`, `shortlist_cap`, `c_shortlist`, `c_low`), the placement and execution (`tiers`, `io`, `threads`,
  `lanes`), `lane`, `start_ms`, `latency_ms` and `ms` (the query's time; in the open loop, `arrival_ms` too, and
  latency counts from the arrival), `stages` (each stage's `ms`, and with `--profile` its reads, bytes and per-step
  times; the stages `query_prep`, `ivf_route` and `ivf_scan` (IVF search), `merge`, `doc_filter` (document-level
  filtering), `rerank`), the documents and bytes read, `ids` (the top k in rank order), and with `--trace`
  `shortlist_ids`. Open-loop rows also carry `seq` (the arrival order), `in_window` (whether the query arrived inside
  the measurement window) and `censored` (true for a query not run by the drain deadline, which has no results).

`tools/summarize.py GT OUT` turns an output into one row per setting: throughput, p50 and p95 latency, Recall@10 and
Recall@100 against the ground truth, reads and MB per query, each stage's mean time, and the `[DISK]` rates.
