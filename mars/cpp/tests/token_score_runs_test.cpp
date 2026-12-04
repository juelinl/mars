// Per-token document maxima of the sorted-list merge (search/stages/reduce/sorted_merge.hpp)
// against a std::map oracle: merging two runs, scalar and SIMD, over five document ID patterns and
// sizes around the vector widths; the accumulator's level merges, compaction and reset over many
// buckets; and maxima kept separately per query token.
#include <fmt/format.h>
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include "core/print.hpp"
#include "search/stages/reduce/sorted_merge.hpp"
using namespace mars::search::detail;
using namespace fmt::literals;

namespace mars::test {

void check(bool ok) {
    if (!ok)
        throw std::runtime_error("sparse merge mismatch");
}

void equal(const token_score_run& run, const std::map<int, float>& expected) {
    check(run.size() == expected.size() && run.ids.size() == run.scores.size());
    size_t i = 0;
    for (auto [doc, score] : expected) {
        check(run.ids[i] == doc && !std::memcmp(&run.scores[i], &score, 4));
        ++i;
    }
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    std::mt19937 rng(190923);
    size_t cases = 0;
    for (int pattern = 0; pattern < 5; ++pattern)
        for (int size : {0, 1, 3, 15, 16, 17, 31, 32, 33, 129, 1024})
            for (int repeat = 0; repeat < 8; ++repeat) {
                token_score_run a, b, out;
                std::map<int, float> oracle;
                for (int side = 0; side < 2; ++side)
                    for (int i = 0; i < size + (side ? repeat : 0); ++i) {
                        int doc = pattern == 0   ? i
                                  : pattern == 1 ? i * 2 + side
                                  : pattern == 2 ? i + side * 10000
                                  : pattern == 3 ? i / 3
                                                 : int(rng() % 4096);
                        float value = float(rng() % 1000) / 1000;
                        (side ? b : a).add(doc, value);
                        auto it = oracle.find(doc);
                        if (it == oracle.end())
                            oracle[doc] = value;
                        else
                            it->second = std::max(it->second, value);
                    }
                for (bool simd : {false, true}) {
                    merge_token_scores(a, b, out, simd);
                    equal(out, oracle);
                    ++cases;
                }
            }
    for (bool simd : {false, true}) {
        token_score_accumulator accumulator;
        std::map<int, float> expected;
        for (int pass = 0; pass < 4; ++pass) {
            accumulator.reset();
            expected.clear();
            for (int bucket = 0; bucket < 65; ++bucket) {
                for (int i = 0; i < 127; ++i) {
                    int doc = rng() % 500;
                    float value = float(rng() % 2000) / 1000;
                    accumulator.run.add(doc, value);
                    expected[doc] = std::max(expected[doc], value);
                }
                accumulator.insert(simd);
            }
            accumulator.finish(simd);
            equal(accumulator.run, expected);
        }
    }
    // Within a query token a repeated document keeps its maximum (0.8, not the later 0.7 or a
    // sum); across query tokens the maxima stay separate.
    query_token_runs tokens;
    tokens[0].run.add(7, 0.8f);
    tokens[0].insert(true);
    tokens[0].run.add(7, 0.7f);
    tokens[0].insert(true);
    tokens[1].run.add(7, 0.6f);
    tokens[1].insert(true);
    for (auto& t : tokens)
        t.finish(true);
    check(tokens[0].run.scores[0] == 0.8f && tokens[1].run.scores[0] == 0.6f);
    mars::print_line("{cases} scalar/SIMD merge cases plus compaction/reset passed",
                     "cases"_a = cases);
}
