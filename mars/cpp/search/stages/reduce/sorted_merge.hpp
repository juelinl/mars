#pragma once
// The sorted-list merge (MARS_IVF_REDUCE=merge, mars_search --reduce merge), WARP's reduction
// and the baseline to the partitioned reduction: each query token's matches are kept as sorted
// runs of (document id, maximum score), merged during the scan, then joined across the 32 query
// tokens.
#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>
#include "core/token_types.hpp"

namespace mars::search::detail {
// One query token's matches: sorted unique document ids and a parallel array of positive maximum
// scores. A run owns its values; it never points into an IVF bucket.
struct token_score_run {
    std::vector<doc_id_t> ids;
    std::vector<float> scores;

    void clear() {
        ids.clear();
        scores.clear();
    }

    bool empty() const { return ids.empty(); }

    size_t size() const { return ids.size(); }

    size_t capacity_bytes() const {
        return ids.capacity() * sizeof(int) + scores.capacity() * sizeof(float);
    }

    // Adds a match; a document already in the run keeps the larger score.
    void add(int doc, float score) {
        if (ids.empty() || doc > ids.back()) {
            ids.push_back(doc);
            scores.push_back(score);
        } else if (doc == ids.back())
            scores.back() = std::max(scores.back(), score);
        else
            add_revisited(doc, score);
    }

private:
    void add_revisited(int doc, float score);

public:
};

// Merges two runs into the third, keeping each document's maximum. Inputs are sorted and unique,
// with finite non-negative scores; the output must not alias an input. `simd`: try the AVX-512
// block path.
void merge_token_scores(const token_score_run&,
                        const token_score_run&,
                        token_score_run&,
                        bool simd);

// Merges one query token's runs like a binary counter: levels[i] holds the merge of 2^i inserted
// runs, so each match is merged about log2(runs) times. insert() adds `run` to the levels;
// finish() merges every level into `run`. capacity_bytes() reports the memory held.
struct token_score_accumulator {
    token_score_run run, scratch;
    std::vector<token_score_run> levels;
    void reset();
    void insert(bool simd);
    void finish(bool simd);
    size_t capacity_bytes() const;
};

using query_token_runs = std::array<token_score_accumulator, 32>;  // one per query token
}  // namespace mars::search::detail
