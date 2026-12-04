#pragma once
// The persisted IVF payloads of a 1-bit index (storage/persisted_ivf.hpp). Each cluster's tokens,
// in inverted-list order, are packed into 32-token FastScan batches followed by their factors and
// document ids; padding entries have factor 0 and document id -1.
#include <string>
#include "search/index.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::construction {
// One cluster's persisted payload: the packed codes, then the factors, then the document ids, each
// padded to a multiple of 32 tokens.
void pack_cluster(const mvr_index& index, size_t cluster, storage::ivf_cluster_buffer& out);
// The clusters of `index` as a source for storage::relayout_persisted_ivf_image: the payloads of
// pack_cluster, each packed and validated when the relayout asks for it. `identity` is
// storage::ivf_fingerprint(index). `index` must outlive the source.
storage::ivf_relayout_source packed_ivf_source(const mvr_index& index, uint64_t identity);
}  // namespace mars::construction
