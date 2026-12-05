# core

The types and helpers every other module shares: document ids and token positions (`token_types.hpp`), aligned
allocation, the identity hash that ties each tier file to its index (`block_hash.hpp`), RaBitQ quantization of one
rotated vector and the query objects the estimators use (`quantization.hpp`, `query.hpp`, `rescale.hpp`), float sums
in the fixed order the encoder's factors depend on (`ordered_sum.hpp`), readers of the raw input files (`io.hpp`), a
minimal JSON reader, and the programs' printed lines (`print.hpp`). `core/rabitq/` holds kernels derived from
RaBitQ-Library and FFHT (`rabitq/NOTICE.md`); it keeps its own formatting.

Depends on: nothing in MARS (vendored {fmt} only).
