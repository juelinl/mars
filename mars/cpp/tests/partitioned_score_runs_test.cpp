// search/stages/reduce/partitioned.hpp and bins.hpp: the csr reduce (partitioned_range_topk over
// partitioned_score_runs) and the bins16 reduce (bins_range_topk with the buffered top-k) against
// an oracle that sums each document's per-token maxima. The top-k documents and scores and the
// counts of entries, documents and unique pairs must match exactly, and the scratch must end all
// zero.
#include <cstring>
#include <map>
#include <random>
#include <stdexcept>
#include "search/stages/reduce/bins.hpp"
#include "search/stages/reduce/partitioned.hpp"
using namespace mars::kernels;
using namespace mars::search;
using namespace mars::search::detail;

namespace mars::test {

void check(bool x) {
    if (!x)
        throw std::runtime_error("partitioned reduction mismatch");
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    std::mt19937 random(23092026);
    for (int repetition = 0; repetition < 12; ++repetition)
        for (size_t docs : {size_t(257), size_t(4096), size_t(5000)})
            for (unsigned shift : {6u, 8u, 12u}) {
                std::vector<partitioned_score_runs> workers(4);
                // The same runs in 16-bit bins at 128 units per 1.0: every score is a multiple of
                // 1/128, so the bins are exact.
                std::vector<packed_score_bins> packed(4);
                partitioned_sources sources;
                packed_bins_sources packed_sources;
                std::map<int, std::array<float, 32>> oracle;
                size_t emitted = 0;
                for (size_t w = 0; w < workers.size(); ++w) {
                    workers[w].reset(docs, shift);
                    packed[w].reset(docs, shift);
                    packed[w].scale = 128;
                    sources.push_back(&workers[w]);
                    packed_sources.push_back(&packed[w]);
                    for (size_t q = 0; q < 32; ++q)
                        for (int bucket = 0; bucket < 11; ++bucket) {
                            token_score_run run;
                            // Repetition 0 emits nothing; odd repetitions crowd every entry into
                            // 13 documents.
                            for (int i = 0; i < (repetition == 0 ? 0 : 17); ++i) {
                                int doc = int(random() % (repetition % 2 ? 13 : docs));
                                float score = float(1 + random() % 100) / 128;
                                run.add(doc, score);
                                oracle[doc][q] = std::max(oracle[doc][q], score);
                            }
                            emitted += run.size();
                            token_score_run copy16 = run;
                            packed[w].append(q, copy16);
                            workers[w].append(q, run);
                            check(run.empty());
                        }
                    workers[w].build();
                }
                std::vector<grouped_candidate> expected;
                size_t pairs = 0;
                for (const auto& [doc, row] : oracle) {
                    float sum = 0;
                    for (float x : row) {
                        sum += x;
                        pairs += x > 0;
                    }
                    expected.push_back({doc, sum});
                }
                std::sort(expected.begin(), expected.end(), grouped_better);
                for (int layout : {0, 1})  // csr (heap), bins16 (fused reduce, buffered top-k)
                    for (size_t k : {size_t(0), size_t(1), size_t(7), size_t(300)})
                        for (size_t threads : {size_t(1), size_t(3)}) {
                            // Ranges dealt round-robin to per-thread heaps or buffers, as the
                            // dynamic loop may.
                            std::vector<std::vector<grouped_candidate>> tops(threads);
                            std::vector<partitioned_reduce_scratch> scratch(threads);
                            range_join_counts total;
                            for (size_t range = 0; range < workers[0].ranges; ++range) {
                                auto& top = tops[range % threads];
                                auto& slot = scratch[range % threads];
                                auto counts =
                                    layout == 1
                                        ? bins_range_topk(packed_sources, range, docs, k, top, slot)
                                        : partitioned_range_topk(
                                              sources, range, docs, k, top, slot);
                                total.entries += counts.entries;
                                total.documents += counts.documents;
                                total.unique_pairs += counts.unique_pairs;
                            }
                            for (auto& s : scratch) {
                                for (float x : s.maxima)
                                    check(x == 0);
                                for (float x : s.sums)
                                    check(x == 0);
                                for (uint64_t x : s.state)
                                    check(x == 0);
                            }
                            std::vector<grouped_candidate> actual;
                            for (auto& t : tops) {
                                if (layout == 1)
                                    finish_buffered_topk(t, std::min(k, docs));
                                actual.insert(actual.end(), t.begin(), t.end());
                            }
                            std::sort(actual.begin(), actual.end(), grouped_better);
                            actual.resize(std::min(k, actual.size()));
                            check(actual.size() == std::min(k, expected.size()));
                            // 16-bit bins: every score in units of 1/128, so the sums are the fp32
                            // sums times 128.
                            for (size_t i = 0; i < actual.size(); ++i) {
                                const float want =
                                    layout == 1 ? expected[i].score * 128 : expected[i].score;
                                check(actual[i].doc_id == expected[i].doc_id &&
                                      !std::memcmp(&actual[i].score, &want, 4));
                            }
                            check(total.entries == emitted && total.documents == oracle.size() &&
                                  total.unique_pairs == pairs);
                        }
                // After a reset, one entry for the last document builds a one-entry CSR.
                for (auto& worker : workers) {
                    worker.reset(docs, shift);
                    check(worker.entries() == 0);
                    token_score_run run;
                    run.add(int(docs - 1), 1);
                    worker.append(0, run);
                    worker.build();
                    check(worker.entries() == 1 && worker.offsets.back() == 1);
                }
            }
}
