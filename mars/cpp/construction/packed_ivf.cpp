#include "construction/packed_ivf.hpp"
#include <cstring>
#include <stdexcept>
#include <vector>
#include "core/rabitq/fastscan.hpp"
#include "core/token_types.hpp"

namespace mars::construction {
void pack_cluster(const mvr_index& index, size_t cid, storage::ivf_cluster_buffer& b) {
    constexpr size_t batch = rabitq::fastscan::kBatchSize;
    const size_t first = index.ivf->cluster_pos[cid],
                 count = index.ivf->cluster_pos[cid + 1] - first;
    const size_t stride = index.padded_dim / 8;
    const token_id_t* tokens = index.ivf->inv_list.data() + first;
    b.tokens = count;
    b.padded_tokens = (count + batch - 1) / batch * batch;
    b.code_stride = stride;
    b.bytes.resize(b.padded_tokens * (stride + 8));
    if (b.bytes.empty())
        return;
    thread_local std::vector<uint8_t> gathered;
    gathered.resize(count * stride);
    for (size_t i = 0; i < count; ++i)
        std::memcpy(gathered.data() + i * stride,
                    index.one_bit_codes.data() + size_t(tokens[i]) * stride,
                    stride);
    for (size_t i = 0; i < count; i += batch)
        rabitq::fastscan::pack_codes(index.padded_dim,
                                     gathered.data() + i * stride,
                                     std::min(batch, count - i),
                                     b.bytes.data() + i * stride);
    auto* factors = reinterpret_cast<float*>(b.bytes.data() + b.padded_tokens * stride);
    auto* doc_ids = reinterpret_cast<doc_id_t*>(factors + b.padded_tokens);
    for (size_t i = 0; i < b.padded_tokens; ++i) {
        factors[i] = i < count ? index.one_bit_factors[tokens[i]] : 0.f;
        doc_ids[i] = i < count ? index.doc_ids[tokens[i]] : -1;
    }
}

storage::ivf_relayout_source packed_ivf_source(const mvr_index& index, uint64_t identity) {
    storage::ivf_relayout_source s;
    s.n = index.n;
    s.d = index.d;
    s.padded = index.padded_dim;
    s.docs = index.num_docs;
    s.clusters = index.n_clusters;
    s.identity = identity;
    const auto& pos = index.ivf->cluster_pos;
    if (pos.size() != index.n_clusters + 1)
        throw std::invalid_argument("packed IVF source: inverted lists missing");
    const uint64_t stride = index.padded_dim / 8;
    for (size_t c = 0; c < index.n_clusters; ++c) {
        s.tokens.push_back(pos[c + 1] - pos[c]);
        s.payload_bytes.push_back(storage::ivf_payload_bytes(s.tokens.back(), stride));
    }
    s.payload = [&index, stride](size_t c, storage::ivf_cluster_buffer& scratch) -> const uint8_t* {
        pack_cluster(index, c, scratch);
        storage::validate_ivf_cluster(scratch,
                                      index.ivf->cluster_pos[c + 1] - index.ivf->cluster_pos[c],
                                      stride,
                                      index.num_docs);
        return scratch.bytes.data();
    };
    return s;
}

}  // namespace mars::construction
