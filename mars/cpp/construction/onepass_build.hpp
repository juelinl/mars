#pragma once
// mars_build --onepass: from raw token embeddings to the final placed and striped bundle in one
// process on CPUs, with no intermediate bundle on disk. Given the same partition and encodings
// (encoded_from), a build in id order placed by mars_build --place at a build's document and IVF
// orders gives that build's files byte for byte, apart from the stored orders' names (see
// tests/onepass_test.cpp).
#include <cstdint>
#include <string>
#include <vector>
#include "construction/bundle_build.hpp"
#include "construction/knn_graph.hpp"

namespace mars::construction {
struct onepass_config {
    // The mars_build configuration. Two defaults differ here: partition.coarse_rescore is 8, so
    // bf16 shortlists get fp32 decisions, and the residual bits are [8], the placed bundle's tier.
    build_config build;
    // Document order (uint32, file position -> document id) and IVF cluster order files, e.g. a
    // bundle's BUNDLE/orders/doc.<name>.u32 and orders/ivf.<name>.u32; empty: computed here.
    // Either way the bundle stores the orders it is laid out in (storage/bundle.hpp: orders/).
    std::string doc_order, ivf_order;
    // The flat and IVF layouts, by place_bundle's names.
    std::string flat_layout = "8-aligned-nofactor", ivf_layout = "aligned-nofactor";
    uint64_t stripe_unit = uint64_t(512) << 10;  // bytes per stripe unit
    knn_graph_options knn;                       // the document kNN graph
    // The document chain order (chain_order's variant, k and seed) and the IVF leaf chain mode.
    std::string chain_variant = "dfs+mean";
    size_t chain_k = 16;
    uint64_t chain_seed = 1;
    std::string ivf_chain = "chain";
    // Optional outputs for checks. orders_out gets graph.npy, cand.npy, doc.order.u32 and
    // ivf.order.u32 (the orders also stored in the bundle). export_encoded gets the partition and
    // encodings as chimera-encoded/1 files, a directory that encoded_from can read. export_partition
    // gets the partition alone (labels, leaf_parent, representatives, coarse): an encoded_from directory
    // that recomputes the encodings, written without keeping the residual records for an export (the
    // spill stays on; Wikipedia's 2.56 B tokens need ~330 GB of 8-bit records).
    std::string orders_out, export_encoded, export_partition;
    // Where the assignment reads the rotated rows: memory (kept from the raw pass), reread (a
    // second raw pass) or auto (memory when they fit in 45% of the available memory).
    std::string assign_source = "auto";
    size_t write_threads = 0;  // per tier write (0: 4 per drive)
    // Where the residual records wait for the document order: spill (written to the drives in
    // token order during the raw pass, then laid out and written window by window) or memory
    // (token order in memory, the tier laid out whole). Imported encodings and export_encoded keep
    // them in memory.
    std::string residual_source = "spill";
    // Spilled tiers: the bytes laid out per window, rounded to whole stripes.
    uint64_t residual_window = uint64_t(1) << 30;
    // Where the k-means training sample waits when the partition is trained here: spill (written to
    // the drives during the raw pass and grouped by parent once the coarse level is known, with
    // only the coarse subset in memory) or memory.
    std::string sample_source = "spill";
    // Rows per streamed chunk of the raw pass and of the reread assignment.
    size_t chunk_rows = size_t(1) << 21;
    // Spilled tiers: threads reading documents back (0: 4 per OpenMP thread).
    size_t residual_read_threads = 0;
    // Whether to write the ivf_lookup tier (token -> IVF position, for the flat tier gathered from
    // the resident IVF, mars_search --tiers ram,ivf,...). Its positions are 32-bit, so a corpus of
    // 2^32 tokens or more needs false; mars_build --ivf-lookup can add the tier later.
    bool ivf_lookup = true;
};

// Parses a mars_build configuration (bundle_build.hpp) with an optional "onepass" object holding
// the fields above. Its "knn" object holds k, iters, hops, rev, stop, kernel, factors, incremental,
// start, seed, mean_dot and graph (only "chamfer"), and its "chain" object variant, k and seed.
// Relative paths resolve against base_dir.
onepass_config parse_onepass_config(const std::string& json_text, const std::string& base_dir = "");
std::string to_json(const onepass_config& config);
// Builds the bundle directory `out` (manifest, rotation, documents, routers, IVF lookup unless
// onepass.ivf_lookup is false, and the stripe sidecars, plus the tier files themselves when there
// are no shard roots) and the tier shards SHARD_ROOT/<out's name>/<path> on none or 2 to 255 shard
// roots. `command` is recorded as provenance. The stages:
//   raw pass   Read the raw embeddings once, streamed with O_DIRECT. Rotate every token, encode
//              its 1-bit code, factor and residual records, add it to its document's unit mean
//              (the kNN graph's start), and keep the training sample, the held-out rows and, for
//              an assignment from memory, the rotated rows.
//   partition  Hierarchical k-means on the sample (hkm.hpp), the held-out report, then every
//              token's leaf.
//   index      The inverted lists and the 1-bit index with its identities.
//   routers, ivf_lookup   The routers and (onepass.ivf_lookup) the token -> IVF position tier.
//   ivf_order  The leaf chain within each parent (placement_order.hpp).
//   knn_graph, doc_order  The document kNN graph (knn_graph.hpp) and its chain order.
//   ivf, flat, residual<b>  Each tier laid out in its final order in memory and written once,
//              straight into the striped layout over the shard roots (io::write_striped), while
//              the next tier is laid out.
// The manifest records per-stage seconds and resident and peak memory.
void build_onepass(const onepass_config& config,
                   const std::string& out,
                   const std::vector<std::string>& shard_roots,
                   const std::string& command);
}  // namespace mars::construction
