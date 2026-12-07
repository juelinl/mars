# Modules

What each module under `cpp/` holds and which modules it may depend on (`tools/check_layering.py` enforces the rules;
[architecture.md](architecture.md) has the layering picture). The public API is [`include/mars/`](../include/mars/).

## core ([`cpp/core/`](../cpp/core/))

The types and helpers every other module shares: document ids and token positions (`token_types.hpp`), aligned
allocation, RaBitQ quantization of one rotated vector and the query objects the estimators use (`quantization.hpp`,
`query.hpp`, `rescale.hpp`), float sums in the fixed order the encoder's factors depend on (`ordered_sum.hpp`),
readers of the raw input files (`io.hpp`), a minimal JSON reader, the library's log (`log.hpp`, lines handed to the
sink a program sets) and the programs' printed lines (`print.hpp`, used only by `apps` and `tests`). `core/rabitq/`
holds kernels derived from RaBitQ-Library and FFHT; its `NOTICE.md` lists MARS's changes, as their license requires,
and it keeps its own formatting.

Depends on: nothing in MARS (vendored {fmt} only).

## exec ([`cpp/exec/`](../cpp/exec/))

How work runs in parallel: `exec::pool`, persistent worker threads shared by every team built on it, and `exec::team`,
the workers one query runs on. Every parallel stage receives its team explicitly instead of reading global thread
settings, so several queries (query lanes) can run side by side. A team shares a pool (the lanes) or owns one (opening
an index, which runs on every thread before the lanes start; tests). A call on one worker runs inline on its caller,
with no pool job and no lock. `affinity.hpp` pins threads. Opening and searching an index run only on teams; OpenMP is
left to what writes an index (the build and the tier images).

Depends on: nothing in MARS (threads).

## config ([`cpp/config/`](../cpp/config/))

The device settings: how the SSD tiers are read (io_uring ring depths and flags, read alignment, read merging), with
their defaults and validation in one place (`settings.hpp`), and the device profiles (`auto`, `i7i`, `generic` or a
file of `MARS_*` KEY=VALUE pairs). The environment is never read. Everything else a search is loaded with is
`search::engine_config` (`search/config.hpp`).

Depends on: nothing in MARS.

## trace ([`cpp/trace/`](../cpp/trace/))

The per-query trace: each stage's wall time and reads, sub-stage timers when detailed, and the ID lists the gamma fit
uses. A stage records into its entry with a `trace::span`; `mars_search` prints the traces as JSON rows.

Depends on: nothing in MARS.

## kernels ([`cpp/kernels/`](../cpp/kernels/))

Pure compute, no I/O or scheduling: one directory per operation, one file per instruction set
(`<op>_<isa>.{hpp,cpp}`; files needing AMX or AVX-512 VNNI are compiled with those flags only). `routing/`: the int8
router's leaf scores; `scan/` and `fastscan/`: the IVF scan's sign-code kernels; `reduce/`: the fused per-document
reduction; `refine/`: one-bit MaxSim for document-level filtering (FastScan tables, the integer kernels on VNNI or AVX-512 BW, AMX); `rerank/`: MaxSim on
the residuals (blocked AVX-512, VNNI, AMX); `gemm/` and `chamfer/`: nearest-centroid search and document Chamfer
scores for index construction. `registry.hpp` lists every implementation with its scalar reference (tests compare the
others against it), and `plan.hpp` resolves the serving kernels once per run against this CPU.

Depends on: core.

## io ([`cpp/io/`](../cpp/io/))

Reading tier files from SSD and loading them into DRAM. `striped_file.hpp`: a tier file as one file or striped over
several drives (MARS's own RAID 0). `uring_reader.hpp`: one io_uring ring for O_DIRECT reads. `fetch.hpp`: a stage's
record reads (IVF leaves, flat records, residual records) as page-aligned extents read by the stage's own workers,
each on its own ring, and consumed as they complete; `fetch_job` and `fetch_trickle` split a read across other work.
`bulk_read.hpp`: whole-file loads for the DRAM-resident tiers. `load_steps.hpp`: where a load's time goes.

Depends on: core, exec, config (and the vendored liburing).

## storage ([`cpp/storage/`](../cpp/storage/))

The index on disk. `block_hash.hpp`: the identity hash that ties each tier file to its index. `bundle.hpp`: the index
directory (`manifest.json` naming every file with its kind, layout, size and CRC32C; `verify_bundle`, also for striped
files). `persisted_ivf.hpp`: the IVF tier's file (leaves of one-bit codes and document ids, page-aligned) with its
resident (DRAM) and partition (SSD) backends. The flat and residual tiers' formats live with their stages in
`search/stages/doc_filter` and `search/stages/rerank`; [formats.md](formats.md) describes every file.

Depends on: core, exec, io, config.

## search ([`cpp/search/`](../cpp/search/))

The serving engine. `searcher.hpp` loads an index and owns its tiers, each in DRAM or on SSD; `search.hpp` runs one
query through the stages in `stages/`; `schedule/` runs a batch of queries one at a time or in several query lanes.
`corpus_shape.hpp` and `rotation.hpp` hold what every stage shares (the index's dimensions, counts and document
offsets, and its random rotation, from `rotation.bin`), and `query_tokens.hpp` the query lengths (16, 32 or 64 tokens); `one_bit_index.hpp` is the token index `mars_build` holds in
memory before it lays out the tier files; `ivf_store.hpp` is the IVF tier as the scans see it (like `flat_store` and
`residual_store` for the other tiers); `tuning.hpp` reads and writes an index's `tuning.json`.

The stages ([`cpp/search/stages/`](../cpp/search/stages/)):

- **query_prep**: rotates a query's tokens like the index and builds, once per query, what the later stages read: the
  RaBitQ query objects for routing and the IVF scan, the refinement tables for document-level filtering, and the
  integer query layouts for reranking.
- **routing**: finds each query token's n_probe IVF leaves with the int8 router: a coarse layer of fp32 centroids,
  then the leaves of the nearest coarse clusters stored as int8 residuals (`ivf_router.hpp`; `ivf_router_builder.hpp`
  writes the router tier at build time).
- **ivf_scan** (token-level filtering, first half): the leaf-owned scan. Workers take whole leaves, score each leaf's
  one-bit codes against every query token routed to it (`kernels/scan`), and append the kept (document, score) entries
  to the reduction's bins. `scan_plan.hpp` groups routing's visits by leaf so each leaf is read once per query.
- **reduce** (token-level filtering, second half): the per-document reduction. The scan's entries sit in (document
  range, query token) bins (`bins.hpp`); each range is reduced into per-document sums of per-token maxima, with the
  missing-token fill, and the best K_doc documents become the candidates.
- **doc_filter** (document-level filtering): scores every candidate from its flat one-bit record (`flat_store.hpp`,
  the flat tier in DRAM or on SSD) and selects the shortlist for reranking, the adaptive shortlist by default
  (`adaptive_shortlist.hpp`, confidence C_shortlist, error scale gamma).
- **rerank**: scores the shortlist from the residual tier and returns the top k with their scores. Progressive
  reranking (`progressive.hpp`) reads every shortlisted document's high plane (4 bits) and the low plane only where the
  covariance bound cannot decide its place (confidence C_low). `residual_store.hpp` and `residual_format.hpp` read and
  write the residual files.

Depends on: core, exec, io, storage, kernels, trace, config.

## construction ([`cpp/construction/`](../cpp/construction/))

The build pipeline (`onepass_build.hpp`), from raw token embeddings to a placed, optionally striped index in one
process. The build is a sequence of stages (`build_stages.hpp`), each a function from the previous stage's artifact
to its own, with only `build_output.hpp` writing the bundle and `build_spill.hpp` holding the two spills the raw pass
streams to the drives. The stages: rotation and one-bit quantization, the hierarchical k-means partition into IVF
leaves (`hkm.hpp`, `hkm_pass.hpp`), the document kNN graph and the placement orders that put similar documents and
co-probed leaves on the same pages (`knn_graph.hpp`, `placement_order.hpp`), and the tier files. `build_config.hpp`
holds the paper's configuration, which a JSON object may override.

Depends on: core, exec, io, storage, kernels, search, trace, config.

## api ([`cpp/api/`](../cpp/api/))

The public C++ API's implementation: [`include/mars/`](../include/mars/) declares it, this module defines it over the
library's modules, and `libmars` is this module over all the others. `index.cpp` opens and searches an index and tunes
it; `build.cpp` builds one; `inspect.cpp` describes, verifies and sizes one; `guard.hpp` turns internal exceptions
into the public ones (`mars/errors.hpp`); `cpu.cpp` checks the CPU, compiled for baseline x86-64 so it runs anywhere.
`engine.hpp` is an opened index with its threads, the one load path behind `mars::index`, `mars_search` and
`mars_tune`; `tuner.hpp` finds the fastest setting per recall target (`index::tune`, `mars_tune`), and
`calibration.hpp` fits gamma.

Depends on: every library module. Only `apps` and `tests` include it.

## apps ([`cpp/apps/`](../cpp/apps/))

The programs ([cli.md](cli.md)): `mars_build` builds an index, `mars_search` searches it, `mars_tune` finds the
fastest setting per recall target and fits gamma (writing `INDEX/tuning.json`), and `mars_bundle` verifies an index or
prints its files. `mars_build` and `mars_bundle` use only the public API. `mars_search` and `mars_tune` are the
benchmark harness (traces, stage timings, open loop, kernel choice) on the internals: `engine.hpp` opens an index
through `api::engine` and prints the load lines, `search_options.hpp` is the command line, and `mars_tune` runs the
library's tuner and prints its result table.

Depends on: every library module.

## tests ([`cpp/tests/`](../cpp/tests/))

One fast test per component, registered with CTest (`ctest` in the build directory, or `./check.sh`). Kernel tests
compare each instruction set against its scalar reference and skip (pass) when the CPU lacks it: AMX tests need an
AMX machine to run.

`golden_test` is the end-to-end check: a synthetic index built at fixed orders and searched in all three placements
with the AVX-512 kernels must reproduce the tier-file hashes and ids stored in `cpp/tests/golden/`. Regenerate them on
purpose with `golden_test cpp/tests/golden --update` and say why in the commit. `api_test` builds, searches and tunes
the same corpus through `libmars` only and must return the same ids.

## python ([`python/`](../python/))

The Python package `mars`. `src/core.cpp` is the extension module `mars._core`: nanobind bindings over the public API
only (the layering check refuses other includes), taking NumPy arrays without copies, returning NumPy arrays that own
their memory, releasing the GIL while the engine works, translating the C++ exceptions into the package's classes and
handing the library's log lines to Python. `mars/__init__.py` is the Python API on top: `build`, `Index` (search,
tune, info), `describe_index`, `verify_index`, `estimate_memory`, `recall`, the exception classes (`Error` and its
subclasses, which also derive from `ValueError` and `OSError` where they fit) and the `mars` logger. `tests/` is the
pytest suite on a small synthetic corpus with brute-force ground truth. `pyproject.toml` (at the repository root) builds
it with scikit-build-core, which configures CMake with `MARS_PYTHON=ON` and installs only the module.

## examples ([`examples/`](../examples/))

Programs that use only the public API, built by `./build.sh` next to the tools; see the
[C++ library page](../docs/cpp.md).
