# Architecture

This page is for contributors: how the code under `cpp/` is organized, how a query moves through it, and where the
hardware-specific parts live. [Concepts](concepts.md) explains the ideas in the paper's terms; [Design
notes](design.md) records the measurements behind the defaults.

## Modules and layering

The engine is C++20. Each top-level directory under `cpp/` is a module built as one static library, and a module may
include only the modules below it. `tools/check_layering.py` enforces the rule on every `#include`, and the CMake
targets link the same way, so a program links only the top module it uses. [modules.md](modules.md) says what each
module holds and which modules it may depend on; the code folders hold no documentation.

```
core, exec, config, trace  <-  kernels, io  <-  storage  <-  search  <-  construction  <-  api  <-  apps
```

The Python package `mars` (`python/`, built by `pip install .` through `pyproject.toml` and scikit-build-core) is
nanobind bindings over the same public API (`python/src/core.cpp`, the module `mars._core`, with the library compiled
in) and the Python layer in `python/mars/__init__.py`.

The public C++ API is `include/mars/` (`mars/mars.hpp` includes it all): `mars::build`, `mars::index` (open, search,
info, tune), `describe_index`, `verify_index`, `estimate_memory`, the exceptions and the log sink. `examples/` shows its use. The `api` module implements it, and the shared library
`libmars` is `api` over every module, exporting only the `MARS_API` symbols; programs that use it need neither the
internal headers nor `-march=native`. The public headers include only each other and the standard library. The library
prints nothing: modules log through `core/log.hpp`, which hands lines to the sink a program sets (the tools set
`print_log`, which prints them as before), and only `apps` and `tests` include `core/print.hpp`. Errors leave the public
functions as `mars::error` and its subclasses (`api/guard.hpp`).

| Module | What it holds |
|---|---|
| `core` | shared numerics and types: token and document id types, quantization, query objects, JSON and printing helpers, and the vendored RaBitQ code (`core/rabitq`) |
| `exec` | the workers a query runs on: `exec::team` (the workers of one query, passed explicitly to every parallel stage) and `exec::pool` (persistent threads shared by all teams) |
| `config` | the device settings (how SSD tiers are read: io_uring rings, read alignment and merging) and their `MARS_*` keys, read from a device profile; the environment is never read |
| `trace` | the per-query trace: each stage's time and reads, and the optional ID lists |
| `kernels` | the scoring kernels, one directory per operation, with one file per instruction set, and the registry that chooses among them |
| `io` | reads and writes: io_uring readers, record fetches for the SSD tiers, bulk loads, striped files |
| `storage` | the index bundle (manifest, file checks, hashes) and the IVF file |
| `search` | the serving engine: the index in memory, the tiers, the six stages and the policies that run batches of queries |
| `construction` | `mars_build`'s pipeline: raw-embedding reader, two-level k-means, kNN graph, placement orders, tier writers |
| `api` | the public API's implementation (`include/mars/`); `api::engine`, an opened index with its threads, the one load path behind `mars::index` and the benchmark programs; and the tuner and gamma fit (`index::tune`, `mars_tune`) |
| `apps` | the four programs: `mars_build` and `mars_bundle` use only the public API; `mars_search` and `mars_tune` are the benchmark harness (traces, stage timings, open loop, kernel choice) on the internals, opening indexes through `api::engine` (`apps/engine` adds their load lines) |
| `tests` | one test program per component, run by `ctest` |

A search is configured in two typed parts (`cpp/search/config.hpp`). The `engine_config` a searcher is loaded with
is fixed for its lifetime: where each tier lives (`placement::dram` or `placement::ssd`), the kernels, the router and
the device settings. The `query_settings` of each request carry `k` and the paper's n_probe, K_doc, C_shortlist (with
its gamma) and C_low. The loaded tiers belong to the searcher and never travel in either, and no code reads
process-wide settings.

## A query's path

`search::searcher` (`cpp/search/searcher.hpp`) owns a loaded index: the router and the IVF, flat and residual tiers,
each resident in DRAM or read from SSD, which the stages see through one `search_context`. `search::search_query` (`cpp/search/search.hpp`) runs one query through six
stages in `cpp/search/stages/`; the paper's token-level filtering is the first four of them together. The keys in the
table are the ones each output row times under `stages`.

| Stage | Key | Directory | Reads | What it does |
|---|---|---|---|---|
| query preparation | `query_prep` | `query_prep` | the rotation | rotates and quantizes the query tokens and builds their Gram matrix |
| routing | `ivf_route` | `routing` | the router | picks the n_probe IVF leaves of each query token |
| IVF scan | `ivf_scan` | `ivf_scan` | IVF tier | scores the probed leaves' one-bit codes and appends the kept matches to per-document-range bins |
| merge | `merge` | `reduce` | (in cache) | combines each range's matches into document scores, fills missing tokens, keeps K_doc |
| document-level filtering | `doc_filter` | `doc_filter` | flat tier | scores the candidates' one-bit records with every query token and cuts the adaptive shortlist |
| reranking | `rerank` | `rerank` | residual planes | scores the shortlist from the high plane, then the low plane where needed |

`cpp/search/schedule/` runs a batch of queries under a policy: one query at a time on one team, or in lanes, each a
closed loop of one query at a time on its own team, or in lanes fed by an open-loop arrival schedule. `api::engine`
sets up the threads and the searcher for `mars::index`, `mars_search` and `mars_tune`, and `apps/mars_search.cpp` prints the rows.

**Names in the code.** A few things are named differently in the code than in the paper:

| In the code | In the paper |
|---|---|
| `corpus_shape`, `rotation` (from `rotation.bin`) | the index's dimensions, counts and random rotation |
| `one_bit_index` (built in memory by `mars_build`) | the token index: each token's one-bit code and document, the inverted lists |
| IVF tier; `leaf` in identifiers | IVF leaves (inverted lists) |
| `centroid_router`, its coarse clusters (parents) | the centroid router |
| flat tier, flat records | document records |
| refinement (`kernels/refine`) | document-level filtering's one-bit scoring |
| residual tier, `residual_hi` and `residual_lo` | the residuals' high and low planes |
| `reduce`, `bins16` | merge: the partitioned reduction and its per-range bins |
| lane | worker (one query at a time on its own threads) |
| bundle | index |

## Kernels and dispatch

Every scoring operation has several implementations, one per instruction set, and a scalar reference that the tests
compare the others against. `kernels/registry.hpp` lists them all with the CPU features each needs, and
`kernels/plan.hpp` resolves the requested names (`mars_search --kernels`, default `auto`) once at start-up into typed
choices, so the stages never parse names or probe the CPU. With `auto`, one-bit refinement and eight-bit reranking use
AMX-INT8 if the CPU has it, else AVX-512 VNNI, else plain AVX-512 (FastScan lookup tables for refinement, a blocked
float kernel for reranking). The router's int8 leaf search follows the same order. The IVF scan and the merge have
one AVX-512 implementation each, and the build's nearest-centroid search uses AMX bf16, AVX-512 bf16 or fp32.

All code is compiled with `-march=native`, and files that use AMX or VNNI are compiled with those instruction sets
enabled explicitly (`cpp/CMakeLists.txt`); the plan never selects a kernel the running CPU lacks. Tests of kernels the
CPU cannot run print a warning and skip that part, so a full check of the AMX paths needs an AMX machine.

## I/O

Every read of a tier on SSD goes through io_uring with O_DIRECT. A stage describes its reads as page-aligned extents
with a callback per record (`io/fetch.hpp`); each worker of the stage keeps up to its ring depth of reads in flight on
its own ring (`io/uring_reader.hpp`) and consumes records as they complete, so reads and scoring overlap without a
separate I/O thread. Reads whose pages touch are merged. The device profile (`mars_search --device`) sets the read
alignment, the merge gap and optional ring features, which are requested explicitly and fail loudly if the kernel
refuses them.

A tier file striped over several drives (`io/striped_file.hpp`) is read through one logical view that maps each
512 KiB unit to its shard, so the stages do not know whether a file is striped. Resident tiers are loaded with large
parallel reads (`io/bulk_read.hpp`).

## The index on disk

An index is a bundle directory with a manifest and one file per tier; the manifest lists every file with its size and
CRC32C, and opening an index checks each file's size and header against the index's identity hashes, so a tier from
another build is refused. [File formats](formats.md) describes every file.

## Tests and checks

Each component has a test program in `cpp/tests/`, and `ctest` runs them all (`build.sh` does this after building).
The `golden` test checks the whole engine end to end: it builds a small synthetic index at fixed orders, searches it at
three settings in all three placements with the AVX-512 kernels, and compares every tier file's CRC32C and every
query's ids with `cpp/tests/golden/`. A change that is meant to alter the index files or the results regenerates them
with `build/cpp/golden_test cpp/tests/golden --update`, and its commit says why.
Two scripts check the source: `tools/check_layering.py` (the module rules above) and `tools/check_format.py`, which
runs clang-format with the repository's `.clang-format` on everything outside the vendored code (`--fix` applies
it).

`./check.sh [BUILD_DIR]` runs everything a change must pass, in one step. It first refuses a host that is not Linux
on x86-64 with AVX-512 F/BW/DQ/VL/CD, then configures and builds a Release build (with Ninja when present), runs
`ctest`, the Python package's tests (`python/tests/`, with pytest against the module built in `BUILD_DIR`; skipped
when the interpreter lacks nanobind, NumPy or pytest; set `PYTHON` to choose one), `tools/check_format.py` (skipped
when clang-format is missing; set `CLANG_FORMAT` to choose one) and `tools/check_layering.py`. It prints a summary per step and exits non-zero on any failure; the logs stay in
`BUILD_DIR` (default `build-check/`).
