# storage

The index on disk. `bundle.hpp`: the index directory (`manifest.json` naming every file with its kind, layout, size
and CRC32C; `verify_bundle`, also for striped files). `persisted_ivf.hpp`: the IVF tier's file (leaves of one-bit
codes and document ids, page-aligned) with its resident (DRAM) and partition (SSD) backends. The flat and residual
tiers' formats live with their stages in `search/stages/doc_filter` and `search/stages/rerank`. `.agents/formats.md`
describes every file.

Depends on: core, exec, io, config.
