#pragma once
// A one-bit index held in memory: what mars_build encodes before it lays the tier files out, and
// what the tests build directly. It owns the rotation, every token's one-bit code and factor, the
// IVF's inverted lists and each token's document. Serving never holds one: the searcher reads the
// shape and the rotation (corpus_shape, rotation) and the tiers from their files.
#include <cstddef>
#include <span>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "core/token_types.hpp"
#include "search/corpus_shape.hpp"
#include "search/rotation.hpp"

namespace mars::storage {
struct ivf_source;
}

namespace mars {
struct one_bit_index {
    corpus_shape shape;
    mars::rotation rotation;
    // num_tokens x padded_dim / 8 bytes of sign bits, and one factor per token.
    aligned_vector_64<char> codes;
    std::vector<float> factors;
    // Leaf l holds the tokens inverted_lists[leaf_offsets[l] .. leaf_offsets[l + 1]).
    std::vector<token_id_t> inverted_lists;
    std::vector<size_t> leaf_offsets;
    std::vector<doc_id_t> token_documents;  // each token's document

    one_bit_index(size_t num_tokens, size_t num_leaves, mars::rotation rotation);

    // Sets the shape's document offsets and token_documents from the documents' token counts.
    void set_document_lengths(const std::vector<int>& lengths);

    // Borrowed view for building or validating a persisted IVF (storage/persisted_ivf.hpp).
    operator storage::ivf_source() const;
};

// What a tier store (flat_store, residual_store) opens against: the shape and the rotation, which
// a tier file's header must match, and the one-bit codes when the index is in memory (to check
// the codes' hash and score from them in tests); empty when serving.
struct tier_source {
    const corpus_shape& shape;
    const mars::rotation& rotation;
    std::span<const char> codes = {};

    tier_source(const corpus_shape& shape,
                const mars::rotation& rotation,
                std::span<const char> codes = {})
        : shape(shape), rotation(rotation), codes(codes) {}

    // An index in memory: its shape, rotation and codes.
    tier_source(const one_bit_index& index)  // NOLINT(google-explicit-constructor)
        : tier_source(index.shape, index.rotation, {index.codes.data(), index.codes.size()}) {}
};

// The IVF source of a served index: its shape only (no codes or lists), so a persisted IVF opens
// against the fingerprint the flat file records.
storage::ivf_source shape_source(const corpus_shape& shape);
}  // namespace mars
