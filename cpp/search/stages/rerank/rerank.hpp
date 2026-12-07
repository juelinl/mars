#pragma once
// The last step of reranking: the top k documents by their reranked score.
#include <cstddef>
#include <vector>

namespace mars::search {
// The k best of `docs`, best first, by score with ties to the smaller document id.
// exact[i] is docs[i]'s score. With `scores`, also their scores, in the same order.
std::vector<size_t> top_k(const std::vector<float>& exact,
                          const std::vector<size_t>& docs,
                          size_t k,
                          std::vector<float>* scores = nullptr);
}  // namespace mars::search
