#pragma once
// The IVF tier as the scans see it: each bucket's IVF one-bit codes, factors and document ids,
// in DRAM or read from SSD through the persisted IVF (storage/persisted_ivf.hpp), plus how the
// tier is scanned and read (ivf_scan_config, set by the searcher).
#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "core/rabitq/fastscan.hpp"
#include "io/fetch.hpp"
#include "search/index.hpp"
#include "search/options.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::search {
// A bucket's first token in the packed layout and its token count.
struct packed_cluster_pos {
    size_t start_token = 0;
    size_t token_count = 0;
};

// How the IVF tier is scanned and read. Load-time choices, set by the searcher from the settings
// (ivf_tier::configure).
struct ivf_scan_config {
    ivf_settings scan;             // reduce, scan epilogue, reduce workers, profiles
    partition_settings partition;  // partition loader (reader threads, coalescing, cache)
    io::fetch_config fetch;        // IVF reads
    bool stream = true;            // overlap fetch with compute (MARS_DISK_STREAM)
};

// The IVF one-bit codes by bucket (a bucket is one of the router's leaves). Every accessor is
// const and may run on any worker.
class ivf_tier {
public:
    // Sets how the tier is scanned and read, before any query.
    void configure(const ivf_scan_config& config);

    [[nodiscard]] const ivf_scan_config& scan_config() const { return scan_config_; }

    // Bucket layout of `index` served from `persisted` (required).
    ivf_tier(const mvr_index& index, std::shared_ptr<storage::persisted_ivf> persisted);
    ivf_tier(const ivf_tier&) = delete;
    ivf_tier& operator=(const ivf_tier&) = delete;
    ivf_tier(ivf_tier&&) noexcept = default;
    ivf_tier& operator=(ivf_tier&&) noexcept = default;

    [[nodiscard]] size_t code_bytes_per_vector() const { return code_bytes_per_vector_; }

    // A bucket's token count, and its count padded to whole 32-token blocks.
    [[nodiscard]] size_t packed_cluster_token_count(size_t cluster_id) const {
        return packed_cluster_pos_[cluster_id].token_count;
    }

    [[nodiscard]] size_t packed_cluster_padded_tokens(size_t cluster_id) const {
        const size_t next_start = (cluster_id + 1 < packed_cluster_pos_.size())
                                      ? packed_cluster_pos_[cluster_id + 1].start_token
                                      : packed_code_bytes_ / code_bytes_per_vector_;
        return next_start - packed_cluster_pos_[cluster_id].start_token;
    }

    // A bucket's codes, factors and document ids: pointers into DRAM, or into the calling
    // thread's copy of the last bucket it read (valid until it reads another bucket).
    [[nodiscard]] const uint8_t* packed_cluster_codes(size_t cluster_id) const {
        if (persisted_->has_resident_view())
            return persisted_->resident_view(cluster_id).codes();
        return materialized_cluster(cluster_id).codes();
    }

    [[nodiscard]] const float* packed_cluster_factors(size_t cluster_id) const {
        if (persisted_->has_resident_view())
            return persisted_->resident_view(cluster_id).factors();
        return materialized_cluster(cluster_id).factors();
    }

    [[nodiscard]] const int* packed_cluster_doc_ids(size_t cluster_id) const {
        if (persisted_->has_resident_view())
            return persisted_->resident_view(cluster_id).doc_ids();
        return materialized_cluster(cluster_id).doc_ids();
    }

    // Reads a bucket into a buffer the caller owns, independent of the thread-local copy.
    void read_packed_cluster(size_t cluster_id, storage::ivf_cluster_buffer& buffer) const {
        persisted_->read_cluster(cluster_id, buffer);
    }

    [[nodiscard]] bool has_resident_view() const { return persisted_->has_resident_view(); }

    [[nodiscard]] storage::ivf_cluster_view resident_view(size_t cid) const {
        return persisted_->resident_view(cid);
    }

    [[nodiscard]] const storage::persisted_ivf* persisted_storage() const {
        return persisted_.get();
    }

    [[nodiscard]] std::shared_ptr<storage::persisted_ivf> persisted_storage_owner() const {
        return persisted_;
    }

private:
    ivf_scan_config scan_config_;
    std::shared_ptr<storage::persisted_ivf> persisted_;
    const storage::ivf_cluster_buffer& materialized_cluster(size_t cid) const;
    size_t code_bytes_per_vector_ = 0;
    size_t packed_code_bytes_ = 0;
    std::vector<packed_cluster_pos> packed_cluster_pos_;
};
}  // namespace mars::search
