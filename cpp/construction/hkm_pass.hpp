#pragma once
// The passes over the raw token embeddings that build a hierarchical k-means partition: a sampling
// pass that keeps rotated training and held-out rows, the held-out comparison of greedy and
// exhaustive leaf assignment, the assignment pass over every token, and the inverted lists.
#include <cstdint>
#include <functional>
#include <string>
#include <vector>
#include "construction/hkm.hpp"
#include "construction/raw_reader.hpp"
#include "core/rabitq/rotator_base.hpp"
#include "core/token_types.hpp"

namespace mars::construction {
// Pass 1: a Bernoulli sample of about `sample` rows for training and about `holdout` further rows
// for the greedy-error report, both rotated to padded_dim.
struct row_sample {
    std::vector<float> sample, held;
    size_t sampled = 0, held_rows = 0;
    double seconds = 0;
};

// Which rows sample_rows takes for training and which it holds out, by a seeded hash of the row.
struct row_sampler {
    uint64_t seed = 0;
    double rate = 0, hold_rate = 0;
    bool take(size_t row) const;
    bool hold(size_t row) const;  // not taken, and held out
};

row_sampler make_row_sampler(size_t n, size_t sample, size_t holdout, uint64_t seed);
row_sample sample_rows(const raw_file& raw,
                       const rabitq::Rotator<float>& rotator,
                       size_t padded_dim,
                       size_t sample,
                       size_t holdout,
                       uint64_t seed);
// Compares greedy leaf assignment (probes 1 to 32) with exhaustive assignment on the held-out rows.
// Returns JSON with the rows, exact_mse, and per probe count the agreement and MSE, or null when
// there are no held-out rows. With fp32_reference and a bf16 back end, the greedy result is also
// compared with the exhaustive fp32 assignment (fp32_exact_mse, agree_fp32, mse_over_fp32_exact).
std::string holdout_report(const hkm_model& model,
                           const row_sample& rows,
                           size_t padded_dim,
                           nearest_backend kind,
                           bool fp32_reference = false);

// Pass 2: the leaf of every token. on_rotated(first, count, rotated) sees each chunk's rotated rows
// before assignment, so encoders can share the rotation.
using rotated_hook = std::function<void(size_t first, size_t count, const float* rotated)>;

struct assignment {
    std::vector<uint32_t> label;  // the leaf of every token
    // token_mse: the mean squared distance of a token to its leaf.
    double token_mse = 0, seconds = 0;
    std::string breakdown;  // JSON: seconds per phase
};

assignment assign_tokens(const raw_file& raw,
                         const rabitq::Rotator<float>& rotator,
                         size_t padded_dim,
                         const hkm_model& model,
                         const hkm_options& options,
                         const rotated_hook& on_rotated = {},
                         size_t chunk = size_t(1) << 22);

// Tokens grouped by leaf, ascending token id within a leaf.
struct inverted_lists {
    std::vector<token_id_t> tokens;    // 64-bit token ids (core/token_types.hpp)
    std::vector<size_t> leaf_offsets;  // leaves + 1 offsets into tokens
};

inverted_lists build_inverted_lists(const std::vector<uint32_t>& label, size_t leaves);

// Partition sizes as JSON: min, p50, p99, p999, max, mean, cv, empty, and scan_weight (sum of
// squared sizes over the sum of sizes, the expected size of the partition holding a random token).
std::string partition_sizes_json(const std::vector<size_t>& pos);
}  // namespace mars::construction
