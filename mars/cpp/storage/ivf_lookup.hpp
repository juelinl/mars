#pragma once
// IVF lookup index (bundle tier ivf_lookup): where each document token sits in the persisted IVF,
// so that the flat tier's 1-bit records can be gathered from the resident IVF instead of read
// from the flat file (mars_search --tiers ram,ivf,ssd).
//
//   [page 0: header]  magic CHIVFLK1, version, tokens n, buckets, padded positions, the
//                     fingerprint of the IVF it was built for, and the block_hash of the
//                     positions
//   [uint32 x n]      token g (global document order: doc_ptrs[d] + t) -> its padded position
//                     in bucket-id order, P = sum_{c' < c} padded_tokens(c') + p for position p
//                     of bucket c
//
// Bucket-id order makes the file independent of the IVF's file layout (relayout_persisted_ivf)
// and of the flat records' placement, so placed bundles reuse it. Buckets are padded to 32
// tokens, so a 32-token block of positions belongs to one bucket: position P is in bucket
// bucket_of_block[P >> 5].
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mars::storage {
class persisted_ivf;
// Each bucket's first padded position in bucket-id order, starts[c], and last the total. Throws if
// the total does not fit in uint32.
std::vector<uint64_t> ivf_bucket_starts(const persisted_ivf& ivf);
// Writes a lookup file (refuses to overwrite). positions[g] must be a padded position below
// `padded` for every token g.
void write_ivf_lookup(const std::string& path,
                      uint64_t ivf_identity,
                      uint64_t buckets,
                      uint64_t padded,
                      const std::vector<uint32_t>& positions);

class ivf_lookup {
public:
    // Reads and checks the file against the persisted IVF: fingerprint, token and bucket counts,
    // padded positions and checksum. Every position must lie on a valid (non-padding) lane of
    // its bucket, and no two tokens may share one.
    ivf_lookup(const std::string& path, const persisted_ivf& ivf);

    size_t tokens() const { return positions_.size(); }

    size_t buckets() const { return starts_.size() - 1; }

    uint64_t ivf_identity() const { return identity_; }

    const uint32_t* positions() const { return positions_.data(); }

    uint32_t position(size_t token) const { return positions_[token]; }

    uint32_t bucket_of(uint32_t position) const { return bucket_of_block_[position >> 5]; }

    uint64_t bucket_start(size_t bucket) const { return starts_[bucket]; }

    size_t memory_bytes() const;

private:
    uint64_t identity_ = 0;
    std::vector<uint32_t> positions_, bucket_of_block_;
    std::vector<uint64_t> starts_;
};
}  // namespace mars::storage
