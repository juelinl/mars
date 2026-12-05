// search/stages/routing/coarse_select.hpp: coarse_select must return the same coarse clusters as a full
// sort in ascending (score, id) order. Scores are continuous, heavily tied or all equal; sizes sit
// around the prefilter cut-offs with ragged tails; probe counts run from 1 to all coarse clusters, so the
// prefilter hits, misses and is bypassed.
#include "search/stages/routing/coarse_select.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <random>
#include <stdexcept>
#include <vector>
#include "core/print.hpp"
using namespace fmt::literals;

int main() {
    using namespace mars;
    using namespace mars::search;
    std::mt19937 rng(5);
    search::coarse_select_scratch scratch;
    size_t cases = 0;
    for (size_t n : {1, 17, 1000, 1024, 1031, 4096, 8200})
        for (int kind = 0; kind < 3; ++kind)
            for (size_t probes : {size_t(1), size_t(7), size_t(64), size_t(128), size_t(300), n})
                for (int trial = 0; trial < 4; ++trial) {
                    std::vector<float> row(n);
                    std::normal_distribution<float> normal(0.f, 1.f);
                    for (auto& x : row)
                        x = kind == 0   ? normal(rng)
                            : kind == 1 ? float(rng() % 16)  // many ties
                                        : 1.f;               // all tied
                    std::vector<search::coarse_cluster> all(n), got(std::min(probes, n));
                    for (size_t i = 0; i < n; ++i)
                        all[i] = {uint32_t(i), row[i]};
                    std::sort(all.begin(),
                              all.end(),
                              [](const search::coarse_cluster& a, const search::coarse_cluster& b) {
                                  return a.score != b.score ? a.score < b.score : a.id < b.id;
                              });
                    search::coarse_select(row.data(), n, probes, scratch, got.data());
                    for (size_t i = 0; i < got.size(); ++i)
                        if (got[i].id != all[i].id || got[i].score != all[i].score)
                            throw std::runtime_error("coarse_select differs from a full sort");
                    ++cases;
                }
    mars::print_line("coarse_select matches a full sort in {cases} cases", "cases"_a = cases);
}
