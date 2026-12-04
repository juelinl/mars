#pragma once
// mars_build's configuration (the JSON that mars_build --onepass reads; onepass_build.hpp adds its
// "onepass" object), the encoded_from file format, the rotation as a matrix, and place_bundle
// (mars_build --place), which rewrites a bundle's tiers in another order or layout.
#include <cstdint>
#include <string>
#include <vector>
#include "construction/hkm.hpp"
#include "core/json.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::construction {
struct build_config {
    std::string data;             // raw embeddings (raw_reader.hpp): int32 n, int32 d, the rows
    std::string doclens;          // int32 count, int32 lengths (tokens in document order)
    uint64_t rotation_seed = 42;  // seed of the FHT-Kac rotation
    // Rows sampled for partition training and held out for the greedy-error report.
    size_t sample = 32000000, holdout = 100000;
    hkm_options hkm;
    // The partition and the codes computed elsewhere, all in the index's rotated basis:
    // labels.u32, representatives.f32, coarse.f32, leaf_parent.u32, codes.u8 (n x padded / 8 bytes
    // of 1-bit codes, least significant bit first), factors.f32 and residual<b>.rec (n records of
    // padded * b / 8 code bytes and a float scale, as encode_residual_record encodes them). Each
    // file starts with a 4 KiB metadata page (see encoded_meta), checked on import. The raw data
    // is not read.
    std::string encoded_from;
    // Routers. "int8" in router_leaves writes the int8 IVF router that MARS serves,
    // router/leaves.sq8.bin (tier router_leaves, layout sq8; see
    // search/stages/routing/ivf_router_builder.hpp). router_bits adds RaBitQ routers with these
    // extra bits (tier router, layouts rabitq-1+<b>), and router_serve names the one served. At
    // least one router is required.
    std::vector<std::string> router_leaves = {"int8"};  // [] for none
    std::vector<size_t> router_bits = {};
    size_t router_serve = 4;
    std::vector<size_t> residual_bits = {4, 8};  // residual tiers residual<b>
    // The residual encoders' scale search: grid, which is faster and near-exact on rotated data,
    // or exact.
    std::string residual_search = "grid";
    bool hash = true;  // CRC32C of every file in the manifest
    // Options of the two-step build (removed 2026-11) with no effect on the one-pass build. They
    // are still accepted and recorded so that existing configurations parse.
    bool verify_ivf = true, keep_intermediates = false;
    size_t threads = 0;  // OpenMP threads (0: the runtime's default)
};

// The rotation as a d x padded_dim float32 matrix: row j is the rotation of unit vector j, so
// rotated = x * matrix. For encoders outside mars_build.
std::vector<float> rotation_matrix(size_t d, uint64_t seed);
// Parses a JSON configuration. Unknown keys are errors, except the top-level `extra_keys` that a
// caller parses itself (e.g. "onepass" for mars_build --onepass). Relative paths are resolved
// against `base_dir`.
build_config parse_build_config(const std::string& json_text,
                                const std::string& base_dir = "",
                                const std::vector<std::string>& extra_keys = {});
// The complete configuration (every default spelled out), as recorded in the manifest.
std::string to_json(const build_config& config);
// encoded_from arrays (format chimera-encoded/1): a 4 KiB metadata page, then the rows. The page
// holds "CHMRDATA", uint32 version 1, the uint32 JSON length, then the JSON: format, kind, rows,
// row_bytes, dtype, basis, rotation_seed and further members.
constexpr size_t kEncodedHeader = 4096;
// Checks a file's metadata against the expected kind, rows (0: any count), row bytes and rotation
// seed, and returns it.
json::value encoded_meta(
    const std::string& path, const std::string& kind, size_t rows, size_t row_bytes, uint64_t seed);
// Creates `path` with its metadata page; the caller appends the rows. extra: further JSON members,
// each starting with ", ".
void write_encoded_header(const std::string& path,
                          const std::string& kind,
                          size_t rows,
                          size_t row_bytes,
                          const std::string& dtype,
                          uint64_t seed,
                          const std::string& extra = "");

// An IVF placement name of place_bundle, parsed: packed or aligned, optionally -delta, then
// optionally -fp16 or -nofactor. `layout` is the name of the layout it writes,
// leaf-ordered[-aligned][-delta][-fp16|-nofactor].
struct ivf_placement {
    bool aligned = false, delta = false;
    storage::factor_format factors = storage::factor_format::fp32;
    std::string layout;
};

ivf_placement parse_ivf_placement(const std::string& name);
// Writes a bundle at `out` whose flat and residual tiers hold the records of `source` in the order
// `placement` gives (a uint32 permutation, file position -> document id, e.g. similar documents
// together so that a query's reads merge; document ids do not change). Records are copied, not
// re-encoded, and the other files are hard-linked or copied. Placement "-" keeps the flat and
// residual tiers as they are. Only the residual tiers in residual_bits are written, in layout
// grouped-ordered. flat_layout names the flat records' layout
// (search/stages/doc_filter/flat_store.hpp), optionally with a -fp16 or -nofactor suffix for the
// factors.
//
// ivf_order, a uint32 permutation (file position -> cluster id), stores the IVF's clusters in that
// order; empty keeps the IVF as it is. ivf_placement then names the layout (parse_ivf_placement):
// aligned keeps each cluster within the fewest 4 KiB pages, packed stores clusters back to back,
// -delta delta-codes the document ids, and -fp16 or -nofactor stores the factors as fp16 or not at
// all.
//
// The source's stored orders (storage/bundle.hpp: orders/) are carried over, and the orders
// applied here are stored too, named by storage::order_name ("given" for a file without a name of
// its own); the same name with other contents is refused.
void place_bundle(const std::string& source,
                  const std::string& placement,
                  const std::string& out,
                  const std::string& command,
                  const std::vector<std::string>& residual_bits = {"4", "8"},
                  const std::string& flat_layout = "32-aligned",
                  const std::string& ivf_order = "",
                  const std::string& ivf_placement = "packed");
}  // namespace mars::construction
