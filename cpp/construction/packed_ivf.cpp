#include "construction/packed_ivf.hpp"
#include <cstring>
#include <stdexcept>
#include <vector>
#include "core/rabitq/fastscan.hpp"
#include "core/token_types.hpp"

namespace mars::construction {
void pack_leaf(const one_bit_index& index, size_t leaf, storage::ivf_leaf_buffer& b) {
    constexpr size_t batch = rabitq::fastscan::kBatchSize;
    const size_t first = index.leaf_offsets[leaf], count = index.leaf_offsets[leaf + 1] - first;
    const size_t stride = index.shape.padded_dim / 8;
    const token_id_t* tokens = index.inverted_lists.data() + first;
    b.tokens = count;
    b.padded_tokens = (count + batch - 1) / batch * batch;
    b.code_stride = stride;
    b.bytes.resize(storage::ivf_payload_bytes(count, stride));
    if (b.bytes.empty())
        return;
    thread_local std::vector<uint8_t> gathered;
    gathered.resize(count * stride);
    for (size_t i = 0; i < count; ++i)
        std::memcpy(
            gathered.data() + i * stride, index.codes.data() + size_t(tokens[i]) * stride, stride);
    for (size_t i = 0; i < count; i += batch)
        rabitq::fastscan::pack_codes(index.shape.padded_dim,
                                     gathered.data() + i * stride,
                                     std::min(batch, count - i),
                                     b.bytes.data() + i * stride);
    auto* doc_ids = reinterpret_cast<doc_id_t*>(b.bytes.data() + b.padded_tokens * stride);
    for (size_t i = 0; i < b.padded_tokens; ++i)
        doc_ids[i] = i < count ? index.token_documents[tokens[i]] : -1;
}

storage::ivf_image_source packed_ivf_source(const one_bit_index& index, uint64_t identity) {
    storage::ivf_image_source s;
    s.num_tokens = index.shape.num_tokens;
    s.dim = index.shape.dim;
    s.padded_dim = index.shape.padded_dim;
    s.num_docs = index.shape.num_docs;
    s.num_leaves = index.shape.num_leaves;
    s.identity = identity;
    const auto& pos = index.leaf_offsets;
    if (pos.size() != index.shape.num_leaves + 1)
        throw std::invalid_argument("packed IVF source: inverted lists missing");
    const uint64_t stride = index.shape.padded_dim / 8;
    for (size_t c = 0; c < index.shape.num_leaves; ++c)
        s.tokens.push_back(pos[c + 1] - pos[c]);
    s.payload = [&index, stride](size_t c, storage::ivf_leaf_buffer& scratch) -> const uint8_t* {
        pack_leaf(index, c, scratch);
        storage::validate_ivf_leaf(scratch,
                                   index.leaf_offsets[c + 1] - index.leaf_offsets[c],
                                   stride,
                                   index.shape.num_docs);
        return scratch.bytes.data();
    };
    return s;
}

}  // namespace mars::construction
