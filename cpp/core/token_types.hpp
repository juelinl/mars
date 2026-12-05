#pragma once
#include <cstdint>

namespace mars {
// Document ids and global token positions, both signed. A document id fits int32 (138 M documents in MS MARCO
// v2) and is what the IVF and flat tiers store per token. A global token position (a token id, or a
// document's first token: the running sum of the document lengths) is 64-bit, so a corpus can hold
// more than 2^32 tokens (Wikipedia 2.6 B, MS MARCO v2 7.9 B). Identities hash these arrays at their
// stored width, so bundles built before 64-bit positions need rebuilding.
using doc_id_t = int32_t;
using token_id_t = int64_t;
// A document's first token: a token position, named for the arrays that hold it
// (corpus_shape::document_offsets and its copies), each num_docs + 1 entries ending at the token
// count.
using doc_offset_t = token_id_t;
}  // namespace mars
