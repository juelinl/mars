// Candidate checks and shortlist selection for refinement (see shortlist.hpp).
#include "search/stages/doc_filter/shortlist.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include "exec/team.hpp"

namespace mars::search {
namespace {
// A team's document bitmap for the duplicate check (all bits clear between calls).
struct candidate_bitmap {
    std::vector<uint64_t> words;
};
}  // namespace

void check_candidates(const exec::team& team,
                      const std::vector<doc_offset_t>& ptr,
                      const std::vector<size_t>& ids) {
    if (ptr.empty() || ptr.front() != 0)
        throw std::invalid_argument("document offsets must begin at zero");
    // Only the candidates' offsets are checked: checking every document's per query would cost
    // time in proportion to the corpus.
    for (auto id : ids) {
        if (id >= ptr.size() - 1)
            throw std::out_of_range("candidate document");
        if (ptr[id + 1] < ptr[id])
            throw std::invalid_argument("invalid document offsets");
    }
    // Set the candidates' bits, then clear exactly those.
    auto& seen = team.shared<candidate_bitmap>().words;
    if (seen.size() < (ptr.size() + 63) / 64)
        seen.assign((ptr.size() + 63) / 64, 0);
    bool duplicate = false;
    for (auto id : ids) {
        const uint64_t bit = uint64_t(1) << (id % 64);
        duplicate |= (seen[id / 64] & bit) != 0;
        seen[id / 64] |= bit;
    }
    for (auto id : ids)
        seen[id / 64] &= ~(uint64_t(1) << (id % 64));
    if (duplicate)
        throw std::invalid_argument("duplicate candidates");
}

std::vector<size_t> select_shortlist(const std::vector<float>& scores, size_t count) {
    for (float s : scores)
        if (std::isnan(s))
            throw std::runtime_error("NaN compressed score");
    count = std::min(count, scores.size());
    std::vector<size_t> selected(scores.size());
    std::iota(selected.begin(), selected.end(), size_t(0));
    // The order is strict, so selecting and then sorting the shortlist equals sorting everything.
    auto order = [&](size_t a, size_t b) {
        return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
    };
    if (count < selected.size())
        std::nth_element(
            selected.begin(), selected.begin() + (count ? count - 1 : 0), selected.end(), order);
    std::sort(selected.begin(), selected.begin() + count, order);
    selected.resize(count);
    return selected;
}

namespace {
// Whether a comes before b in the shortlist: higher score, then lower index (select_shortlist's
// order).
template <class E>
bool before(const E& a, const E& b) {
    return a.score != b.score ? a.score > b.score : a.index < b.index;
}
}  // namespace

void running_shortlist::insert(entry e) {
    auto worse = [](const entry& a, const entry& b) {
        return before(a, b);
    };  // heap front: the worst kept
    std::lock_guard<std::mutex> guard(lock_);
    if (heap_.size() == count_) {
        if (!before(e, heap_.front()))
            return;
        std::pop_heap(heap_.begin(), heap_.end(), worse);
        heap_.back() = std::move(e);
    } else {
        heap_.push_back(std::move(e));
    }
    std::push_heap(heap_.begin(), heap_.end(), worse);
    if (heap_.size() == count_)
        floor_.store(heap_.front().score, std::memory_order_relaxed);
}

std::vector<running_shortlist::kept> running_shortlist::take() {
    std::lock_guard<std::mutex> guard(lock_);
    std::sort(
        heap_.begin(), heap_.end(), [](const entry& a, const entry& b) { return before(a, b); });
    std::vector<kept> out;
    out.reserve(heap_.size());
    for (auto& e : heap_)
        out.push_back({e.index, std::move(e.words)});
    heap_.clear();
    floor_.store(-std::numeric_limits<float>::infinity(), std::memory_order_relaxed);
    return out;
}
}  // namespace mars::search
