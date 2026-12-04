// search/stages/reduce/bins.cpp: the fused bins16 reduce (bins_range_topk with the buffered top-k)
// and its two-pass variant (--reduce-passes 2)
// against a scalar reference that reduces each range one entry and one document at a time. The
// top-k, the buffered threshold and the counts of entries, documents and unique (document, token)
// pairs must match exactly, and the top-k must equal a bounded heap's. Random bins from several
// workers cover repeated entries, tied sums, partial chunks, shifted sums and k from 0 to all.
#include <fmt/format.h>
#include <algorithm>
#include <limits>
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

struct reference_result {
    std::vector<grouped_candidate> top;
    float threshold = -std::numeric_limits<float>::infinity();
    size_t entries = 0, documents = 0, pairs = 0;
};

// The reference for one range: per-token maxima, sums in token order (with the missing-token fill's
// shifts and base when shifted), documents in first-touch order, then the buffered top-k's loop or
// a bounded heap.
static void reference_range(const packed_bins_sources& sources,
                            size_t range,
                            size_t docs,
                            size_t k,
                            bool buffered,
                            const partitioned_reduce_scratch& config,
                            reference_result& out) {
    const unsigned shift = sources.front()->shift;
    const size_t lo = range << shift, width = size_t(1) << shift;
    if (lo >= docs)
        return;
    std::vector<float> maxima(width, 0), sums(width, 0);
    std::vector<int> order;
    for (size_t q = 0; q < 32; ++q) {
        std::vector<int> touched;
        for (const auto* source : sources)
            source->for_each_chunk(range, q, [&](const uint32_t* packed, size_t n) {
                out.entries += n;
                for (size_t j = 0; j < n; ++j) {
                    const int o = int(packed[j] & 0xffff);
                    if (maxima[o] == 0)
                        touched.push_back(o);
                    maxima[o] = std::max(maxima[o], float(packed[j] >> 16));
                }
            });
        out.pairs += touched.size();
        for (int o : touched) {
            if (sums[o] == 0)
                order.push_back(o), sums[o] = config.shifted ? config.shift_base : 0.f;
            sums[o] += maxima[o] + (config.shifted ? config.shift[q] : 0.f);
            maxima[o] = 0;
        }
    }
    out.documents += order.size();
    const auto better = [](const grouped_candidate& a, const grouped_candidate& b) {
        return grouped_better(a, b);
    };
    for (int o : order) {
        const grouped_candidate item{int(lo) + o, sums[o]};
        if (!k)
            continue;
        if (buffered) {
            if (item.score < out.threshold)
                continue;
            out.top.push_back(item);
            if (out.top.size() >= 2 * k) {
                std::nth_element(out.top.begin(),
                                 out.top.begin() + std::ptrdiff_t(k - 1),
                                 out.top.end(),
                                 better);
                out.threshold = out.top[k - 1].score;
                out.top.resize(k);
            }
        } else if (out.top.size() < k) {
            out.top.push_back(item);
            std::push_heap(out.top.begin(), out.top.end(), better);
        } else if (item.score >= out.top.front().score && better(item, out.top.front())) {
            std::pop_heap(out.top.begin(), out.top.end(), better);
            out.top.back() = item;
            std::push_heap(out.top.begin(), out.top.end(), better);
        }
    }
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    std::mt19937 random(11102026);
    size_t compared = 0;
    for (int trial = 0; trial < 90; ++trial) {
        const unsigned shift = trial % 3 ? 15 : 10;
        const size_t docs = 1 + random() % (3 << shift);
        const size_t sources_n = 1 + random() % 4;
        // Narrow integer scores give many tied sums, so the document-ID tie-break decides.
        const bool narrow = trial % 2;
        const bool shifted = trial % 5 == 1;
        std::vector<packed_score_bins> bins(sources_n);
        for (auto& b : bins)
            b.reset(docs, shift);
        const size_t entries = random() % 40000;
        for (size_t e = 0; e < entries; ++e) {
            auto& b = bins[random() % sources_n];
            const int doc = int(random() % std::min<size_t>(docs, 2000 + random() % docs));
            b.add(random() % 32, doc, uint16_t(narrow ? 1 + random() % 8 : 1 + random() % 65535));
        }
        packed_bins_sources sources;
        for (auto& b : bins)
            sources.push_back(&b);
        partitioned_reduce_scratch config;
        if (shifted) {
            config.shifted = true;
            config.shift_base = float(1 << 19);
            for (float& s : config.shift)
                s = -float(random() % 16000);
        }
        const size_t ranges = bins.front().ranges;
        for (unsigned passes : {1u, 2u})  // the fused pass, and the two-pass kernels
            for (size_t k : {size_t(0), size_t(1), size_t(7), size_t(50), size_t(100000)}) {
                reference_result want, heap;
                partitioned_reduce_scratch sc = config;
                std::vector<grouped_candidate> got;
                size_t got_entries = 0, got_documents = 0, got_pairs = 0;
                for (size_t r = 0; r < ranges; ++r) {
                    reference_range(sources, r, docs, k, true, sc, want);
                    reference_range(sources, r, docs, k, false, sc, heap);
                    const auto c = bins_range_topk(sources, r, docs, k, got, sc, passes);
                    got_entries += c.entries, got_documents += c.documents,
                        got_pairs += c.unique_pairs;
                }
                check(got_entries == want.entries && got_documents == want.documents &&
                          got_pairs == want.pairs,
                      "counts");
                check(sc.threshold == want.threshold, "buffered threshold");
                finish_buffered_topk(got, std::min(k, docs));
                finish_buffered_topk(want.top, std::min(k, docs));
                std::sort_heap(got.begin(), got.end(), grouped_better);
                std::sort_heap(want.top.begin(), want.top.end(), grouped_better);
                std::sort_heap(heap.top.begin(), heap.top.end(), grouped_better);
                check(got.size() == want.top.size() && got.size() == heap.top.size(), "top size");
                for (size_t i = 0; i < got.size(); ++i) {
                    check(got[i].doc_id == want.top[i].doc_id && got[i].score == want.top[i].score,
                          "same top-k");
                    check(got[i].doc_id == heap.top[i].doc_id && got[i].score == heap.top[i].score,
                          "the heap's top-k");
                }
                compared += got.size();
            }
    }
    mars::print_line("fused_reduce_test: OK ({compared} candidates compared)",
                     "compared"_a = compared);
    return 0;
}
