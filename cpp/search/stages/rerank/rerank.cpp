#include "search/stages/rerank/rerank.hpp"
#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace mars::search {
std::vector<size_t> top_k(const std::vector<float>& exact,
                          const std::vector<size_t>& docs,
                          size_t k,
                          std::vector<float>* scores) {
    if (exact.size() != docs.size())
        throw std::runtime_error("exact score count mismatch");
    std::vector<size_t> rank(docs.size());
    std::iota(rank.begin(), rank.end(), size_t(0));
    const auto better = [&](size_t a, size_t b) {
        return exact[a] != exact[b] ? exact[a] > exact[b] : docs[a] < docs[b];
    };
    // The order is strict, so partitioning out the best k and sorting them equals a full sort.
    const size_t keep = std::min(k, rank.size());
    if (keep && keep < rank.size())
        std::nth_element(rank.begin(), rank.begin() + (keep - 1), rank.end(), better);
    rank.resize(keep);
    std::sort(rank.begin(), rank.end(), better);
    if (scores) {
        scores->resize(rank.size());
        for (size_t i = 0; i < rank.size(); ++i)
            (*scores)[i] = exact[rank[i]];
    }
    for (auto& i : rank)
        i = docs[i];
    return rank;
}
}  // namespace mars::search
