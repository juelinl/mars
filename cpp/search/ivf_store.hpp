#pragma once
// The IVF tier as the scans see it: each leaf's IVF one-bit codes and document ids,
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
#include "search/corpus_shape.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::search {
// A leaf's first token in the packed layout and its token count.
struct packed_leaf_pos {
    size_t start_token = 0;
    size_t token_count = 0;
};

// How the IVF scan and its reduction run (stages/ivf_scan/leaf_owned_scan.cpp): the scan scores
// the one-bit codes with the 4-bit query (one quantization step for the whole query, so every
// score is an exact integer), the kept matches go straight into per-(document range, query token)
// bins (stages/reduce/bins.hpp), a query token a document lacks counts half its mean kept score
// (the missing-token fill), and each document range is reduced into the worker's top k (the
// partitioned reduction).
struct ivf_scan_settings {
    // The range is 1 << range_shift documents: 2^16, the most its 16-bit offsets address (fewer
    // ranges, fewer bins to reset and walk per query; against 2^15, with identical ids: MS MARCO v2
    // hybrid +27% and all SSD +7%, Wikipedia hybrid +10%, MS MARCO hybrid +4%). Tests narrow it.
    unsigned range_shift = 16;
    // The per-leaf cost profile and the scan's diagnostics (tests and tools).
    bool cost_profile = false;
    bool stage1_diagnostics = false;
};

// How the IVF tier is scanned and read. Load-time choices, set by the searcher from its
// engine_config (ivf_store::configure).
struct ivf_scan_config {
    ivf_scan_settings scan;  // reduce range, profiles
    io::fetch_config fetch;  // IVF reads from SSD
};

// The IVF one-bit codes by leaf (a leaf is one of the router's leaves). Every accessor is
// const and may run on any worker.
class ivf_store {
public:
    // Sets how the tier is scanned and read, before any query.
    void configure(const ivf_scan_config& config);

    [[nodiscard]] const ivf_scan_config& scan_config() const { return scan_config_; }

    // Leaf layout of `index` served from `persisted` (required).
    ivf_store(const corpus_shape& shape, const storage::persisted_ivf& persisted);
    ivf_store(const ivf_store&) = delete;
    ivf_store& operator=(const ivf_store&) = delete;
    ivf_store(ivf_store&&) noexcept = default;
    ivf_store& operator=(ivf_store&&) noexcept = default;

    [[nodiscard]] size_t code_bytes_per_vector() const { return code_bytes_per_vector_; }

    // A leaf's token count, and its count padded to whole 32-token blocks.
    [[nodiscard]] size_t packed_leaf_token_count(size_t leaf_id) const {
        return packed_leaf_pos_[leaf_id].token_count;
    }

    [[nodiscard]] size_t packed_leaf_padded_tokens(size_t leaf_id) const {
        const size_t next_start = (leaf_id + 1 < packed_leaf_pos_.size())
                                      ? packed_leaf_pos_[leaf_id + 1].start_token
                                      : packed_code_bytes_ / code_bytes_per_vector_;
        return next_start - packed_leaf_pos_[leaf_id].start_token;
    }

    // Reads a leaf of the DRAM-resident IVF into a buffer the caller owns.
    void read_packed_leaf(size_t leaf_id, storage::ivf_leaf_buffer& buffer) const {
        persisted_->read_leaf(leaf_id, buffer);
    }

    [[nodiscard]] bool has_resident_view() const { return persisted_->has_resident_view(); }

    [[nodiscard]] storage::ivf_leaf_view resident_view(size_t cid) const {
        return persisted_->resident_view(cid);
    }

    // The persisted IVF the tier serves (owned by the caller, which keeps it alive).
    [[nodiscard]] const storage::persisted_ivf& persisted() const { return *persisted_; }

private:
    ivf_scan_config scan_config_;
    const storage::persisted_ivf* persisted_;
    size_t code_bytes_per_vector_ = 0;
    size_t packed_code_bytes_ = 0;
    std::vector<packed_leaf_pos> packed_leaf_pos_;
};
}  // namespace mars::search
