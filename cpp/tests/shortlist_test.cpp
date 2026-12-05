// The refinement's candidate check and shortlist (search/stages/doc_filter/shortlist.hpp) and the
// reranking's top k, composed as search::search_query composes them, against an exact MaxSim
// oracle: tied and mixed 1-bit scores, several shortlist sizes, and NaN, duplicate and out-of-range
// failures. running_shortlist, fed from several workers, must keep select_shortlist's shortlist.
#include "search/stages/doc_filter/shortlist.hpp"
#include <algorithm>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include "core/print.hpp"
#include "exec/team.hpp"
#include "search/stages/rerank/rerank.hpp"

namespace mars::test {

void check(bool ok) {
    if (!ok)
        throw std::runtime_error("shortlist assertion");
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    {
        // 17 documents of 1 to 4 two-dimensional tokens (d - 8, t).
        std::vector<mars::doc_offset_t> ptr{0};
        std::vector<float> data;
        for (int d = 0; d < 17; ++d) {
            for (int t = 0; t < d % 4 + 1; ++t) {
                data.push_back(float(d - 8));
                data.push_back(float(t));
            }
            ptr.push_back(data.size() / 2);
        }
        // Query tokens (1, 0) and (0, 1): exact score of document d = (d - 8) + (d % 4).
        const float query[] = {1, 0, 0, 1};
        auto exact = [](size_t d) {
            return int(d) - 8 + int(d % 4);
        };
        // Exact MaxSim of a document from the in-memory vectors.
        auto maxsim = [&](size_t doc) {
            float sum = 0;
            for (size_t q = 0; q < 2; ++q) {
                float best = -std::numeric_limits<float>::infinity();
                for (auto t = ptr[doc]; t < ptr[doc + 1]; ++t)
                    best = std::max(
                        best, query[2 * q] * data[2 * t] + query[2 * q + 1] * data[2 * t + 1]);
                sum += best;
            }
            return sum;
        };
        // As search_query: check, shortlist by 1-bit score, score exactly, take the top k.
        auto search = [&](const mars::exec::team& team,
                          const std::vector<size_t>& candidates,
                          const std::vector<float>& compressed,
                          size_t shortlist,
                          size_t k) {
            mars::search::check_candidates(team, ptr, candidates);
            std::vector<size_t> docs;
            std::vector<float> scores;
            for (size_t i : mars::search::select_shortlist(compressed, shortlist)) {
                docs.push_back(candidates[i]);
                scores.push_back(maxsim(candidates[i]));
            }
            return mars::search::top_k(scores, docs, k);
        };
        std::vector<size_t> ids(17);
        std::iota(ids.begin(), ids.end(), 0);
        // The top k of `shortlist`, by exact score and then by document.
        auto oracle = [&](const std::vector<size_t>& shortlist, size_t k) {
            auto out = shortlist;
            std::sort(out.begin(), out.end(), [&](size_t a, size_t b) {
                return exact(a) != exact(b) ? exact(a) > exact(b) : a < b;
            });
            out.resize(std::min(k, out.size()));
            return out;
        };
        // All 1-bit scores tie: candidate order decides the shortlist.
        const std::vector<float> tied(ids.size(), 1);
        for (size_t threads : {1, 2, 4})
            for (size_t r : {0, 1, 7, 17, 25}) {
                const mars::exec::team team(threads);
                check(search(team, ids, tied, r, 5) ==
                      oracle({ids.begin(), ids.begin() + std::min(r, ids.size())}, 5));
            }
        // Different 1-bit scores over shuffled candidates.
        for (int seed = 0; seed < 20; ++seed) {
            std::rotate(ids.begin(), ids.begin() + 1, ids.end());
            std::vector<float> mixed;
            for (size_t i = 0; i < ids.size(); ++i)
                mixed.push_back(float((ids[i] * 7 + seed) % 11));
            std::vector<size_t> order(ids.size());
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                return mixed[a] != mixed[b] ? mixed[a] > mixed[b] : a < b;
            });
            std::vector<size_t> shortlist;
            for (size_t j = 0; j < 7; ++j)
                shortlist.push_back(ids[order[j]]);
            check(search(mars::exec::team(3), ids, mixed, 7, 5) == oracle(shortlist, 5));
        }
        const mars::exec::team two(2);
        auto fails = [](auto&& f) {
            try {
                f();
            } catch (const std::exception&) {
                return true;
            }
            return false;
        };
        auto nan = tied;
        nan[3] = std::numeric_limits<float>::quiet_NaN();
        check(fails([&] { search(two, ids, nan, 7, 5); }));
        std::sort(ids.begin(), ids.end());
        auto duplicate = ids;
        duplicate[1] = duplicate[0];
        check(fails([&] { search(two, duplicate, tied, 7, 5); }));
        auto outside = ids;
        outside[2] = 17;
        check(fails([&] { search(two, outside, tied, 7, 5); }));
        check(fails([&] { mars::search::top_k({1, 2}, {0}, 1); }));
        // The team's duplicate bitmap is clear again after a failed check.
        check(search(two, ids, tied, 7, 5) == oracle({ids.begin(), ids.begin() + 7}, 5));
        // running_shortlist, offered candidates from several workers in any order, keeps
        // select_shortlist's shortlist (heavy ties included) and each kept candidate's words.
        for (int seed = 0; seed < 30; ++seed) {
            const size_t n = 500 + 37 * seed;
            std::vector<float> scores(n);
            for (size_t i = 0; i < n; ++i)
                scores[i] = float((i * 2654435761u + seed) % (seed % 3 ? 97 : 5));
            for (size_t count : {size_t(0), size_t(1), size_t(13), size_t(256), n, n + 9}) {
                mars::search::running_shortlist running(std::min(count, n));
                const mars::exec::team team(4);
                team.for_each(n, [&](size_t i, size_t) {
                    running.offer(i, scores[i], [&](std::vector<uint64_t>& words) {
                        words.assign(i % 3 + 1, i);
                    });
                });
                const auto kept = running.take();
                const auto expect = mars::search::select_shortlist(scores, count);
                check(kept.size() == expect.size());
                for (size_t j = 0; j < kept.size(); ++j)
                    check(kept[j].index == expect[j] && kept[j].words.size() == expect[j] % 3 + 1 &&
                          kept[j].words[0] == expect[j]);
            }
        }
        {
            mars::search::running_shortlist running(3);
            check(fails(
                [&] { running.offer(0, std::numeric_limits<float>::quiet_NaN(), [](auto&) {}); }));
        }
        mars::print_line(
            "shortlist and top k match the MaxSim oracle for tied and mixed scores; the running shortlist "
            "matches the selection; failures and read pool reuse passed");
    }
}
