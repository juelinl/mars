#pragma once
// Refinement's selection helpers: checking the candidates, and choosing the shortlist for
// reranking (the best candidates by flat one-bit score).
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>
#include "core/token_types.hpp"

namespace mars::exec {
class team;
}

namespace mars::search {
// Throws unless every candidate is a document of doc_ptrs (document offsets starting at zero) and
// appears once. The duplicate check uses a per-team bitmap, which is cheaper than sorting the
// IDs, so one call per team runs at a time.
void check_candidates(const exec::team& team,
                      const std::vector<doc_offset_t>& doc_ptrs,
                      const std::vector<size_t>& candidates);
// Indices of the `count` best scores, best first: higher score, then lower index. Throws on a NaN
// score.
std::vector<size_t> select_shortlist(const std::vector<float>& scores, size_t count);

// The same selection made while candidates are scored, by any worker in any order. It keeps the
// best `count` seen so far and a copy of each one's sign words, so a candidate's record is not
// needed once it has been offered. take() gives exactly select_shortlist's indices, best first,
// with their words.
class running_shortlist {
public:
    explicit running_shortlist(size_t count) : count_(count) {}

    // Offers candidate i. When it is among the best so far, fill(words) writes its sign words,
    // outside the lock. Thread-safe; throws on a NaN score.
    template <class F>
    void offer(size_t i, float score, F&& fill) {
        if (std::isnan(score))
            throw std::runtime_error("NaN compressed score");
        if (!count_ || score < floor_.load(std::memory_order_relaxed))
            return;
        entry e{score, i, {}};
        fill(e.words);
        insert(std::move(e));
    }

    struct kept {
        size_t index;
        std::vector<uint64_t> words;
    };

    std::vector<kept> take();

private:
    struct entry {
        float score;
        size_t index;
        std::vector<uint64_t> words;
    };

    void insert(entry e);
    size_t count_;
    std::mutex lock_;
    std::vector<entry> heap_;  // worst at the front
    // The worst kept score once count_ are kept; it only rises, so a lower score is rejected
    // without the lock.
    std::atomic<float> floor_{-std::numeric_limits<float>::infinity()};
};
}  // namespace mars::search
