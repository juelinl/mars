// search/stages/reduce/bins.cpp: the fused bins16 reduce with 32-bit states (fused_update32)
// against the same reduce with 64-bit states (allow_state32 false) on the same
// bins: the top-k (IDs and scores), the buffered threshold and the counts of entries, documents and
// unique (document, token) pairs must match exactly. Random bins from several workers cover 16-,
// 32- and 64-token queries, score bounds 64, 896 (7 x 128, the 4-bit query) and 1023 (the largest
// the 32-bit state takes), repeated entries, tied sums, the missing-token fill, range sizes 2^10
// to 2^16, every chunk scheme and k from 0 to all. The 32-bit state must be used exactly when every
// sum fits 16 bits: always with in-range fill shifts (64 tokens x 1023 included), and not when large
// shifts widen the range.
#include <fmt/format.h>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>
#include "core/print.hpp"
#include "search/stages/reduce/bins.hpp"
using namespace mars::search;
using namespace mars::search::detail;
using namespace fmt::literals;

namespace mars::test {

static void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

struct run_result {
    std::vector<grouped_candidate> top;
    float threshold = 0;
    size_t entries = 0, documents = 0, pairs = 0;
    bool used32 = false, used64 = false;
};

static run_result reduce_all(const packed_bins_sources& sources,
                             size_t ranges,
                             size_t docs,
                             size_t k,
                             partitioned_reduce_scratch sc) {
    run_result r;
    for (size_t range = 0; range < ranges; ++range) {
        const auto c = bins_range_topk(sources, range, docs, k, r.top, sc);
        r.entries += c.entries, r.documents += c.documents, r.pairs += c.unique_pairs;
    }
    r.threshold = sc.threshold;
    r.used32 = !sc.state32.empty();
    r.used64 = !sc.state.empty();
    finish_buffered_topk(r.top, std::min(k, docs));
    std::sort_heap(r.top.begin(), r.top.end(), grouped_better);
    return r;
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    std::mt19937 random(30112027);
    size_t compared = 0, runs32 = 0, fallbacks = 0;
    for (int trial = 0; trial < 120; ++trial) {
        const int32_t bound = trial % 3 == 0 ? 64 : trial % 3 == 1 ? 896 : 1023;
        const unsigned shift = (trial / 3) % 3 == 0 ? 10 : (trial / 3) % 3 == 1 ? 15 : 16;
        const size_t docs = 1 + random() % (3u << shift);
        const size_t sources_n = 1 + random() % 3;
        const bool narrow = trial % 2;  // narrow scores: many tied sums
        const bool shifted = (trial / 9) % 2 == 1;
        // Out-of-range fill shifts (every 7th shifted trial): the 64-bit state must take over.
        const bool out_of_range = shifted && trial % 7 == 0;
        const int scheme = (trial / 18) % 3;  // geometric, fixed 64, mixed per token
        const size_t tokens = trial % 5 < 2 ? 64 : trial % 5 < 4 ? 32 : 16;
        std::vector<packed_score_bins> bins(sources_n);
        for (auto& b : bins) {
            b.reset(docs, shift, tokens);
            for (size_t t = 0; t < tokens; ++t)
                if (scheme == 1 || (scheme == 2 && t % 2 == 0))
                    b.first[t] = 2, b.last[t] = 2;
        }
        const size_t entries = random() % 60000;
        for (size_t e = 0; e < entries; ++e) {
            auto& b = bins[random() % sources_n];
            const int doc = int(random() % std::min<size_t>(docs, 2000 + random() % docs));
            const int32_t score =
                narrow ? 1 + int32_t(random() % 8) : 1 + int32_t(random() % bound);
            b.add(random() % tokens, doc, uint16_t(score));
        }
        packed_bins_sources sources;
        for (auto& b : bins)
            sources.push_back(&b);
        partitioned_reduce_scratch config;
        config.score_bound = bound;
        if (shifted) {
            config.shifted = true;
            config.shift_base = float(1 << 19);
            for (size_t t = 0; t < tokens; ++t)
                config.shift[t] = -float(random() % (out_of_range ? 16000 : bound / 2 + 2));
        }
        // The 32-bit state fits when the sums' range, [sum of min(0, shift), sum of max(0, bound +
        // shift)], spans fewer than 2^16 values.
        int64_t low = 0, high = 0;
        for (size_t t = 0; t < tokens; ++t) {
            const int64_t add = int64_t(config.shift[t]);
            low += std::min<int64_t>(0, add), high += std::max<int64_t>(0, bound + add);
        }
        const bool fits = high - low < 65536;
        check(out_of_range || fits, "in-range shifts must fit the 32-bit state");
        for (size_t k : {size_t(0), size_t(1), size_t(7), size_t(50), size_t(100000)}) {
            partitioned_reduce_scratch wide = config, narrow_state = config;
            wide.allow_state32 = false;
            const run_result want = reduce_all(sources, bins.front().ranges, docs, k, wide);
            const run_result got = reduce_all(sources, bins.front().ranges, docs, k, narrow_state);
            check(!want.used32, "--reduce-state 64 used 32-bit states");
            if (entries && docs) {
                if (!fits)
                    check(got.used64 && !got.used32, "a range beyond 16 bits did not fall back");
                else
                    check(got.used32 && !got.used64, "the 32-bit state was not used");
            }
            runs32 += got.used32, fallbacks += !fits;
            check(got.entries == want.entries && got.documents == want.documents &&
                      got.pairs == want.pairs,
                  "counts");
            check(got.threshold == want.threshold, "buffered threshold");
            check(got.top.size() == want.top.size(), "top size");
            for (size_t i = 0; i < got.top.size(); ++i)
                check(got.top[i].doc_id == want.top[i].doc_id &&
                          got.top[i].score == want.top[i].score,
                      "same top-k");
            compared += got.top.size();
        }
    }
    mars::print_line(
        "state32_reduce_test: OK ({runs} 32-bit runs, {fallbacks} fallbacks, {compared} candidates "
        "compared)",
        "runs"_a = runs32,
        "fallbacks"_a = fallbacks,
        "compared"_a = compared);
    return 0;
}
