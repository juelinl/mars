#pragma once
// mars_build's configuration (construction/onepass_build.hpp builds from it). The defaults are the
// paper's; mars_build takes the inputs on its command line and an optional JSON file of overrides.
#include <cstdint>
#include <string>
#include "construction/hkm.hpp"

namespace mars::construction {
struct build_config {
    std::string data;             // raw embeddings (raw_reader.hpp): int32 n, int32 d, the rows
    std::string doclens;          // int32 count, int32 lengths (tokens in document order)
    uint64_t rotation_seed = 42;  // seed of the FHT-Kac rotation
    // Rows sampled for partition training (0: from the corpus size, see resolve_partition) and
    // held out for the greedy-error report.
    size_t sample = 0, holdout = 100000;
    // The two-level k-means partition (hkm.hpp): leaves and parents from the corpus size
    // (resolve_partition; 0 until resolved), the fastest nearest-centroid back end, bf16
    // shortlists rescored in fp32 (top 8).
    hkm_options hkm = [] {
        hkm_options o;
        o.leaves = o.parents = 0;
        o.coarse_rescore = 8;
        return o;
    }();
    // Build at given placement orders instead of computing them: uint32 files (file position ->
    // document id, and -> IVF leaf id), e.g. another bundle's orders/doc.<name>.u32 and
    // orders/ivf.<name>.u32. A build at a bundle's own orders reproduces its files byte for byte
    // (the computed document order varies from run to run: the kNN graph's threads race).
    std::string doc_order, ivf_order;
    uint64_t stripe_unit = uint64_t(512) << 10;  // bytes per stripe unit over the shard roots
    bool hash = true;                            // CRC32C of every file in the manifest
    size_t threads = 0;                          // OpenMP threads (0: the runtime's default)

    // Not in the JSON configuration (tests set it to exercise small windows): the residual bytes
    // laid out per window, rounded to whole stripes.
    uint64_t residual_window = uint64_t(1) << 30;
};

// Fills the partition sizes the configuration leaves at 0 from the corpus's token count, as the
// paper sized them (LoTTE, HotpotQA and MS MARCO at 266-597 M tokens: 524,288 leaves, 4,096
// parents; Wikipedia, 2.56 B: 2,097,152 and 4,096; MS MARCO v2, 7.93 B: 8,388,608 and 8,192):
//   leaves  = max(p2(tokens / 1000), min(2^19, p2(tokens / 512))), p2 the nearest power of two:
//             about 1,000 tokens per leaf, and at least one leaf per ~512 tokens up to 2^19;
//   parents = max(min(4096, leaves / 128), leaves / 1024);
//   sample  = leaves x 61.04 (32 M rows per 2^19 leaves; the paper's 61 rows per leaf).
void resolve_partition(build_config& config, size_t tokens);
// Parses a JSON configuration over the defaults. Unknown keys are errors. Relative paths are
// resolved against `base_dir`. Keys (all optional): data, doclens, rotation {seed}, partition {sample, holdout, parents, leaves,
// coarse_points, coarse_iters, leaf_iters, probes, seed, backend, coarse_rescore}, doc_order,
// ivf_order, stripe_unit, hash, threads.
build_config parse_build_config(const std::string& json_text, const std::string& base_dir = "");
// The complete configuration (every default spelled out), as recorded in the manifest.
std::string to_json(const build_config& config);
}  // namespace mars::construction
