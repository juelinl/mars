// ivf_tier: the packed bucket layout and the per-thread copy of a bucket read from SSD.
#include "search/ivf_tier.hpp"

#include <cstdint>
#include <stdexcept>
#include <utility>

namespace mars::search {
ivf_tier::ivf_tier(const mvr_index& index, std::shared_ptr<storage::persisted_ivf> persisted)
    : persisted_(std::move(persisted)) {
    if (!persisted_)
        throw std::invalid_argument("ivf_tier needs a persisted IVF");
    code_bytes_per_vector_ = index.padded_dim / 8;
    size_t padded = 0;
    for (size_t c = 0; c < index.n_clusters; ++c) {
        size_t n = persisted_->cluster_tokens(c);
        packed_cluster_pos_.push_back({padded, n});
        padded += (n + 31) / 32 * 32;  // whole 32-token blocks
    }
    packed_code_bytes_ = padded * code_bytes_per_vector_;
}

void ivf_tier::configure(const ivf_scan_config& config) {
    scan_config_ = config;
}

// The calling thread's copy of bucket `cid`, read unless it is the copy already held. The copy is
// keyed by the persisted IVF's instance id, so a copy from another tier is never reused.
const storage::ivf_cluster_buffer& ivf_tier::materialized_cluster(size_t cid) const {
    struct slot {
        uint64_t owner = 0;
        size_t cid = SIZE_MAX;
        storage::ivf_cluster_buffer bytes;
    };

    thread_local slot scratch;
    if (scratch.owner != persisted_->instance_id() || scratch.cid != cid) {
        // Invalidate before I/O so a failed read cannot expose a partial buffer.
        scratch.owner = 0;
        scratch.cid = SIZE_MAX;
        persisted_->read_cluster(cid, scratch.bytes);
        scratch.owner = persisted_->instance_id();
        scratch.cid = cid;
    }
    return scratch.bytes;
}

}  // namespace mars::search
