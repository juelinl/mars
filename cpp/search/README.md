# search

The serving engine. `searcher.hpp` loads an index and owns its tiers, each in DRAM or on SSD; `search.hpp` runs one
query through the six stages in `stages/` (query_prep, routing, ivf_scan and reduce together as token-level
filtering, doc_filter as document-level filtering, rerank); `schedule/` runs a batch of queries one at a time or in
several query lanes. `corpus_shape.hpp` and `rotation.hpp` hold what every stage shares (the index's dimensions,
counts and document offsets, and its random rotation, from `rotation.bin`); `one_bit_index.hpp` is the token index
mars_build holds in memory before it lays out the tier files; `ivf_store.hpp` is the IVF tier as the scans see it (like `flat_store` and `residual_store` for the other tiers).

Depends on: core, exec, io, storage, kernels, trace, config.
