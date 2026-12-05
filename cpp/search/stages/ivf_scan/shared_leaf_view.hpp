#pragma once
// The leaf view the scan kernels read.
#include "storage/persisted_ivf.hpp"

namespace mars::search {
// A read-only view of one leaf's IVF one-bit codes and document IDs. It owns nothing:
// the DRAM-resident IVF, or the buffer the leaf was read into from SSD, keeps the payload alive
// until every reader finishes (a buffer holds no page lease). The tile kernels see only these
// const pointers, never thread-local scratch or buffer pools.
struct shared_leaf_view {
    storage::ivf_leaf_view buffer;

    shared_leaf_view(const storage::ivf_leaf_buffer& b) : buffer(b.view()) {}

    shared_leaf_view(storage::ivf_leaf_view b) : buffer(b) {}

    const uint8_t* packed_leaf_codes(size_t) const { return buffer.codes(); }

    const int* packed_leaf_doc_ids(size_t) const { return buffer.doc_ids(); }

    size_t code_bytes_per_vector() const { return buffer.code_stride; }
};
}  // namespace mars::search
