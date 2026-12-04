// The sorted-list merge's run merges (sorted_merge.hpp).
#include "search/stages/reduce/sorted_merge.hpp"
#include <immintrin.h>
#include <algorithm>
#include <stdexcept>

namespace mars::search::detail {
void token_score_run::add_revisited(int doc, float score) {
    // Out of order: a repeated route can revisit this query token's documents in the same bucket.
    const auto it = std::lower_bound(ids.begin(), ids.end(), doc);
    const auto pos = size_t(it - ids.begin());
    if (it != ids.end() && *it == doc)
        scores[pos] = std::max(scores[pos], score);
    else {
        ids.insert(it, doc);
        scores.insert(scores.begin() + pos, score);
    }
}

void merge_token_scores(const token_score_run& a,
                        const token_score_run& b,
                        token_score_run& out,
                        bool simd) {
    if (&out == &a || &out == &b)
        throw std::invalid_argument("token merge output aliases input");
    out.clear();
    out.ids.reserve(a.size() + b.size());
    out.scores.reserve(a.size() + b.size());
    size_t i = 0, j = 0;
    auto copy = [&](const token_score_run& from, size_t pos, size_t n) {
        out.ids.insert(out.ids.end(), from.ids.begin() + pos, from.ids.begin() + pos + n);
        out.scores.insert(
            out.scores.end(), from.scores.begin() + pos, from.scores.begin() + pos + n);
    };
    while (i < a.size() && j < b.size()) {
        if (simd && a.size() - i >= 16 && b.size() - j >= 16) {
            // The next 16 ids of each run, one per lane. When all 16 lanes are equal (compare mask
            // 0xffff), both runs hold the same 16 documents: merge them in registers with a
            // per-lane maximum and store them at once.
            const auto ai = _mm512_loadu_si512(a.ids.data() + i),
                       bj = _mm512_loadu_si512(b.ids.data() + j);
            if (_mm512_cmpeq_epi32_mask(ai, bj) == 0xffff) {
                const auto x = _mm512_loadu_ps(a.scores.data() + i),
                           y = _mm512_loadu_ps(b.scores.data() + j);
                // Match std::max, which prefers the first argument on ties: y only where x < y.
                const auto value = _mm512_mask_mov_ps(x, _mm512_cmp_ps_mask(x, y, _CMP_LT_OQ), y);
                const auto pos = out.size();
                out.ids.resize(pos + 16);
                out.scores.resize(pos + 16);
                _mm512_storeu_si512(out.ids.data() + pos, ai);
                _mm512_storeu_ps(out.scores.data() + pos, value);
                i += 16;
                j += 16;
                continue;
            }
            // Otherwise copy an unmatched prefix in one operation. na: how many of a's next 16 ids
            // are below b's next id (the lanes the less-than compare sets, a prefix since a is
            // ascending); they precede everything left in b. nb: the same for b. Runs that
            // interleave closely fall to the scalar step.
            const unsigned na = __builtin_popcount(
                unsigned(_mm512_cmplt_epi32_mask(ai, _mm512_set1_epi32(b.ids[j]))));
            const unsigned nb = __builtin_popcount(
                unsigned(_mm512_cmplt_epi32_mask(bj, _mm512_set1_epi32(a.ids[i]))));
            if (na >= 4) {
                copy(a, i, na);
                i += na;
                continue;
            }
            if (nb >= 4) {
                copy(b, j, nb);
                j += nb;
                continue;
            }
            // Interleaved ids defeat the block path; skip its overhead for the rest of this merge.
            simd = false;
        }
        if (a.ids[i] < b.ids[j]) {
            out.ids.push_back(a.ids[i]);
            out.scores.push_back(a.scores[i++]);
        } else if (b.ids[j] < a.ids[i]) {
            out.ids.push_back(b.ids[j]);
            out.scores.push_back(b.scores[j++]);
        } else {
            out.ids.push_back(a.ids[i]);
            out.scores.push_back(std::max(a.scores[i++], b.scores[j++]));
        }
    }
    copy(a, i, a.size() - i);
    copy(b, j, b.size() - j);
}

void token_score_accumulator::reset() {
    run.clear();
    scratch.clear();
    for (auto& x : levels)
        x.clear();
}

void token_score_accumulator::insert(bool simd) {
    if (run.empty())
        return;
    size_t level = 0;
    while (level < levels.size() && !levels[level].empty()) {
        merge_token_scores(levels[level], run, scratch, simd);
        levels[level].clear();
        std::swap(run, scratch);
        scratch.clear();
        ++level;
    }
    if (level == levels.size())
        levels.emplace_back();
    std::swap(levels[level], run);
    run.clear();
}

void token_score_accumulator::finish(bool simd) {
    for (auto& x : levels)
        if (!x.empty()) {
            if (run.empty())
                std::swap(run, x);
            else {
                merge_token_scores(run, x, scratch, simd);
                std::swap(run, scratch);
                scratch.clear();
                x.clear();
            }
        }
}

size_t token_score_accumulator::capacity_bytes() const {
    size_t bytes = run.capacity_bytes() + scratch.capacity_bytes();
    for (const auto& x : levels)
        bytes += x.capacity_bytes();
    return bytes;
}
}  // namespace mars::search::detail
