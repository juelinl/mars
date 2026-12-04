# Data formats

The files MARS reads and writes, and the files the experiments write. The corpora's raw files (token embeddings,
document lengths, queries, ground truth, labels) are described in [`dataset/README.md`](../dataset/README.md). All
binary files are little endian.

## Index bundle

`mars/index.sh` builds one bundle per corpus and placement variant (`dataset/<d>/mars/final`, `planes`, and the
variants `fastscan`, `docorder`, `docorder-fastscan`). A bundle is a directory with a manifest and one file per tier and layout
(`mars/cpp/storage/bundle.hpp`):

```
BUNDLE/
  manifest.json
  rotation.bin                         the random rotation (and the index's dimensions)
  documents.bin                        document lengths (the doclens format)
  router/leaves.sq8.bin                int8 router over the IVF leaves (tier router_leaves; the default router)
  router/rabitq-1+4bit.bin             RaBitQ router over the IVF leaves (tier router; optional)
  base/ivf/1bit.<layout>.bin           one-bit codes of every token, grouped by IVF leaf (tier ivf)
  base/ivf/lookup.bucket-order.bin     token -> position in the IVF (tier ivf_lookup; gathers flat records from
                                       an IVF in DRAM, placement ram,ivf,ssd)
  base/flat/1bit.<layout>.bin          one-bit records of every document's tokens (tier flat)
  base/residual/8bit.<layout>.bin      eight-bit residual records (tier residual8)
  base/residual/8bit-{hi,lo}.<layout>.bin
                                       the residual's high and low four-bit planes (tiers residual_hi, residual_lo;
                                       progressive reranking; added by mars_bundle planes)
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
hashes. `mars/index.sh --download` compares a rebuilt bundle's hashes with the paper's.

**Layout names** say how a tier's records are arranged on 4 KiB pages. For the paper's indexes:
- IVF `leaf-ordered-aligned-nofactor`: leaves in the placement order; a leaf moves to the next page whenever that
  makes it touch fewer pages; no per-token factors (for normalized tokens the one-bit estimator's factor is nearly
  constant).
- Flat `8-aligned-nofactor-ordered`: sign codes in 8-token token-major groups, documents in the placement order,
  no factors (the `fastscan` variant: RaBitQ-Library's 32-token FastScan layout, `32-aligned-nofactor`).
- Residual `grouped-ordered`: documents in the placement order, back to back; a document moves to a fresh page only
  when it would otherwise touch one page more than it needs.

**Striped files.** When the drives in `DRIVES` hold the index, each tier file is striped over them (MARS's own RAID
0): the bundle holds a text sidecar `PATH.stripes` (`mars/cpp/io/striped_file.hpp`) with the line `stripe <bytes>`
(the stripe unit, 512 KiB) followed by one shard path per line; unit `u` of the file lies in shard `u mod n`. The
shards live in `DRIVE/mars-<d>-<variant>/`. With `DRIVES` empty (one drive), the tier files are plain files in the
bundle; `mars_build` stripes over two or more shard roots only.

**Residual files** (`mars/cpp/search/stages/rerank/residual_format.hpp`) start with an 8-byte magic and an
88-byte header recording the shape and the hashes of the index's one-bit codes, document mapping and rotation, so a
residual file opens only against the index it was built for. Version 2 uses 4 KiB pages (layout 3, grouped);
version 3 holds codes only (the low plane, whose scales are the high plane's divided by 16). The identity hashes are
taken over 64-bit token positions (token ids and document offsets are 64-bit throughout,
`mars/cpp/core/token_types.hpp`), so indexes built by earlier engines, which hashed 32-bit arrays, do not
open: rebuild them (`mars/index.sh`). Within a document, all tokens' codes come first, then their float scales.
The high plane keeps each code's top four bits with 16 times the eight-bit scale, so the four-bit kernels score it as
the eight-bit score with every low four-bit value at its midpoint; the eight-bit record is rebuilt exactly from both
planes.

**IVF files** (`mars/cpp/storage/persisted_ivf.hpp`) start with the magic `CHIVF003`; version 4 stores delta-coded
document IDs and version 5 names its factor and ID formats in a 128-byte header.

## Build configuration and placement orders

`mars/build.json` is the configuration `mars_build --onepass` builds the index with (rotation, two-level k-means
partition with 524,288 leaves, router, eight-bit residuals; `mars/index.sh` adds the data paths and thread count and
writes the result to `dataset/<d>/mars/onepass.json`; `mars_build --defaults DATA DOCLENS` prints every key with
its default, and `mars/cpp/construction/onepass_build.hpp` describes them). The placement orders are two files of uint32: the document order (one entry
per document) and the IVF leaf order (one per leaf). Every index stores the two it was laid out in (`orders/` above):
a build from scratch computes them, `--download` takes the paper's from the store (`backup/orders/doc.order.u32`,
`ivf.order.u32`), beside the paper's partition (`backup/enc`), so the rebuilt index is the paper's byte for byte. The
variants read the final index's stored orders; `docorder` and `docorder-fastscan` use identity orders of the same
lengths (document-ID order instead of similarity order).

## Plans

A plan lists the settings one search process runs, one per line, each over every query in turn. For MARS
(`mars/search.sh`): `NAME N_PROBE K_DOC C_SHORTLIST`, where `N_PROBE` is the IVF leaves probed per query token,
`K_DOC` the candidates refined with one-bit records, and `C_SHORTLIST` the adaptive shortlist's confidence (a
decimal, e.g. `0.955`) or a fixed shortlist length (an integer, e.g. `424`); an optional fifth column `C_LOW` sets
progressive reranking's confidence (default 0.99, as in every paper run). Names follow the pattern `n32-k1800-c955`
(adaptive) or `n48-k1800-s424` (fixed). Each baseline's `search.sh` documents its own plan columns.

The experiments' plans (`script/plans/<experiment>.tsv`) have one row per table cell or figure point: the cell's
keys, the system, its `search.sh` configuration and the plan line (`script/plans/README.md`). The paper's values for the
same cells are in `script/reference/<experiment>.tsv`, keyed by the same columns (`script/reference/README.md`).

## Search output

`mars_search` writes to standard output (the `.out` file of each process) and standard error (`.err`):
- `>>>` lines: what was loaded (bundle, router, resident tiers, rerank mode);
- `[CONFIG]` (the run's settings as JSON), `[THREADS]`, `[KERNELS]` (the kernels chosen and available), `[LOAD]` and
  `[LOAD-STEPS]` (load time and memory), `[WARMUP]`;
- per setting and pass: `[RUN]` (queries, lanes, wall time, `qps`), `[DISK]` (what the drives served during the pass:
  GB read, GB/s, read requests/s, 4 KiB pages/s, mean request size, per-drive min/max GB/s), `[URING]` (io_uring
  counters);
- one JSON row per query and setting: `query`, `config` (the setting's name), `pass`, the setting (`nprobe`,
  `k_doc`, `shortlist_cap`, `c_shortlist`, `c_low`), `latency_ms` and `ms` (the query's time; with all lanes
  busy in a closed loop, the query's own time), `stages` (each stage's `ms`, and with `--profile` its reads, bytes
  and per-step times; the stages `query_prep`, `ivf_route` and `ivf_scan` (IVF search), `merge`, `doc_filter`
  (document-level filtering), `rerank`), the documents and bytes read, and `ids` (the top 100 in rank order).

`script/py/summarize.py` turns an output into one row per setting (`.sum.tsv`): throughput, p50 and p95 latency,
Recall@10 and Recall@100 against the ground truth, reads and MB per query, each stage's mean time, and the `[DISK]`
rates. `script/py/memrun.py` samples the process tree's proportional set size while it runs (`.mem.json`: peak PSS
in GiB, the paper's memory column).

## Error-model dumps (Figure 7)

`--dump-shortlist FILE` and `--dump-intervals FILE` write binary records per query; their layouts are documented in
`script/py/em25.py` (`read_kr`, `read_cov`), which reads them, and in `mars/cpp/search/stages/rerank/progressive.cpp`,
which writes them.
