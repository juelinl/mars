// ivf_store: the packed leaf layout.
#include "search/ivf_store.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace mars::search {
ivf_store::ivf_store(const corpus_shape& shape, const storage::persisted_ivf& persisted)
    : persisted_(&persisted) {
    code_bytes_per_vector_ = shape.padded_dim / 8;
    size_t padded = 0;
    for (size_t c = 0; c < shape.num_leaves; ++c) {
        size_t n = persisted_->leaf_tokens(c);
        packed_leaf_pos_.push_back({padded, n});
        padded += (n + 31) / 32 * 32;  // whole 32-token blocks
    }
    packed_code_bytes_ = padded * code_bytes_per_vector_;
}

void ivf_store::configure(const ivf_scan_config& config) {
    scan_config_ = config;
}

}  // namespace mars::search
