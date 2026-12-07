#pragma once
// The persisted IVF payloads of a 1-bit index (storage/persisted_ivf.hpp). Each leaf's tokens,
// in inverted-list order, are packed into 32-token FastScan batches followed by their document ids;
// padding entries have document id -1.
#include <string>
#include "search/one_bit_index.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::construction {
// One leaf's persisted payload: the packed codes, then the document ids, each padded to a
// multiple of 32 tokens.
void pack_leaf(const one_bit_index& index, size_t leaf, storage::ivf_leaf_buffer& out);
// The leaves of `index` as a source for storage::persisted_ivf_image: the payloads of
// pack_leaf, each packed and validated when the image asks for it. `identity` is
// storage::ivf_fingerprint(index). `index` must outlive the source.
storage::ivf_image_source packed_ivf_source(const one_bit_index& index, uint64_t identity);
}  // namespace mars::construction
