#pragma once
// An index's shape: its dimensions, its token and document counts, and where each document's
// tokens start. Every stage that addresses a token or a document reads it; a searcher loads it from
// the bundle's rotation.bin (dimensions and counts) and documents.bin (document lengths).
#include <cstddef>
#include <vector>
#include "core/token_types.hpp"

namespace mars {
struct corpus_shape {
    size_t num_tokens = 0;
    size_t dim = 0;         // the embedding dimension
    size_t padded_dim = 0;  // dim padded to a multiple of 64: the rotation's and the codes' width
    size_t num_leaves = 0;  // IVF leaves
    size_t num_docs = 0;
    // Each document's first token, num_docs + 1 entries ending at num_tokens.
    std::vector<doc_offset_t> document_offsets;

    // A document's token count. Inline: called per document in refinement and reranking.
    size_t doc_len(size_t doc) const { return document_offsets[doc + 1] - document_offsets[doc]; }

    // Sets num_docs and document_offsets from the documents' token counts; throws unless they
    // add up to num_tokens.
    void set_document_lengths(const std::vector<int>& lengths);
};
}  // namespace mars
