#pragma once
// The bucket view the scan kernels read.
#include "storage/persisted_ivf.hpp"

namespace mars::search {
// A read-only view of one bucket's IVF one-bit codes, factors and document IDs. It owns nothing:
// the DRAM-resident IVF, or the buffer the bucket was read into from SSD, keeps the payload alive
// until every reader finishes (a buffer holds no page lease). The tile kernels see only these
// const pointers, never thread-local scratch or buffer pools.
struct shared_cluster_view {
    storage::ivf_cluster_view buffer;

    shared_cluster_view(const storage::ivf_cluster_buffer& b) : buffer(b.view()) {}

    shared_cluster_view(storage::ivf_cluster_view b) : buffer(b) {}

    const uint8_t* packed_cluster_codes(size_t) const { return buffer.codes(); }

    const float* packed_cluster_factors(size_t) const { return buffer.factors(); }

    const int* packed_cluster_doc_ids(size_t) const { return buffer.doc_ids(); }

    size_t code_bytes_per_vector() const { return buffer.code_stride; }
};
}  // namespace mars::search
