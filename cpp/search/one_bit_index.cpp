// A one-bit index in memory (one_bit_index.hpp).
#include "search/one_bit_index.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars {
one_bit_index::one_bit_index(size_t num_tokens, size_t num_leaves, mars::rotation rotation)
    : rotation(std::move(rotation)) {
    shape.num_tokens = num_tokens;
    shape.dim = this->rotation.dim();
    shape.padded_dim = this->rotation.padded_dim();
    shape.num_leaves = num_leaves;
}

void one_bit_index::set_document_lengths(const std::vector<int>& lengths) {
    shape.set_document_lengths(lengths);
    token_documents.resize(shape.num_tokens);
    for (size_t doc = 0; doc < shape.num_docs; ++doc)
        for (size_t t = 0; t < size_t(lengths[doc]); ++t)
            token_documents[shape.document_offsets[doc] + t] = doc_id_t(doc);
}

one_bit_index::operator storage::ivf_source() const {
    storage::ivf_source s = shape_source(shape);
    s.codes = {codes.data(), codes.size()};
    s.factors = factors;
    s.token_documents = token_documents;
    if (!leaf_offsets.empty()) {
        s.has_ivf = true;
        s.inverted_lists = inverted_lists;
        s.leaf_offsets = leaf_offsets;
    }
    const auto* r = &rotation;
    s.rotate = [r](const float* in, float* out) {
        r->rotate(in, out);
    };
    return s;
}

storage::ivf_source shape_source(const corpus_shape& shape) {
    storage::ivf_source s;
    s.num_tokens = shape.num_tokens;
    s.dim = shape.dim;
    s.padded_dim = shape.padded_dim;
    s.num_docs = shape.num_docs;
    s.num_leaves = shape.num_leaves;
    s.document_offsets = shape.document_offsets;
    return s;
}
}  // namespace mars
