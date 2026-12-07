#pragma once
// mars_build: from raw token embeddings to the placed and striped bundle in one process
// on CPUs, with no intermediate bundle on disk.
#include <string>
#include <vector>
#include "construction/build_config.hpp"

namespace mars::construction {
// Builds the bundle directory `out` (manifest, rotation, documents, router and the stripe
// sidecars, plus the tier files themselves when there are no shard roots) and the tier shards
// SHARD_ROOT/<out's name>/<path> on none or 2 to 255 shard roots. `command` is recorded as
// provenance. Partition sizes left at 0 are resolved from the token count (resolve_partition), and
// the manifest records the resolved configuration. The stages:
//   raw pass   Read the raw embeddings once, streamed with O_DIRECT. Rotate every token, encode
//              its 1-bit code and factor and its 8-bit residual record (spilled to the drives in
//              token order), add it to its document's unit mean (the kNN graph's start), and keep
//              the training sample (spilled to the drives), the held-out rows and, for an
//              assignment from memory, the rotated rows.
//   partition  Hierarchical k-means on the sample (hkm.hpp), the held-out report, then every
//              token's leaf.
//   index      The inverted lists and the 1-bit index with its identities.
//   router     The int8 IVF router (search/stages/routing/ivf_router_builder.hpp).
//   ivf_order  The leaf chain within each parent (placement_order.hpp).
//   knn_graph, doc_order  The document kNN graph (knn_graph.hpp) and its chain order.
//   ivf, flat  Each tier laid out in its final order in memory and written once, straight into
//              the striped layout over the shard roots (io::write_striped), while the next tier is
//              laid out.
//   residual_hi, residual_lo  The 8-bit residual's high and low planes, each laid out window by
//              window in document order from the spilled records and written as it goes.
// Given orders (doc_order, ivf_order) replace the order stages. The manifest records per-stage
// seconds and resident and peak memory. build_stages.hpp has one function per stage, and
// build_output.hpp writes the bundle.
void build_onepass(build_config config,
                   const std::string& out,
                   const std::vector<std::string>& shard_roots,
                   const std::string& command);
}  // namespace mars::construction
