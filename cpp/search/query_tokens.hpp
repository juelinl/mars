#pragma once
// The query lengths a search takes: every query has 16, 32 or 64 token embeddings (ColBERTv2 and
// most late-interaction encoders use 32). They are powers of two, so per-token tables index by a
// shift, and multiples of 16, so the kernels' 16-token groups need no tails.
#include <cstddef>

namespace mars::search {
constexpr size_t kMaxQueryTokens = 64;

constexpr bool supported_query_tokens(size_t tokens) {
    return tokens == 16 || tokens == 32 || tokens == 64;
}

// log2 of a supported query length.
constexpr unsigned query_token_shift(size_t tokens) {
    return tokens == 64 ? 6 : tokens == 32 ? 5 : 4;
}
}  // namespace mars::search
