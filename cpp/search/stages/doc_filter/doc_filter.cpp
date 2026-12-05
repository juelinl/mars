// Document-level filtering (see doc_filter.hpp): scoring the candidates' flat one-bit records
// and selecting the shortlist for reranking.
#include "search/stages/doc_filter/doc_filter.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <vector>
#include "exec/team.hpp"
#include "search/stages/doc_filter/shortlist.hpp"

namespace mars::search {
namespace {
double ms_since(std::chrono::steady_clock::time_point trace) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - trace)
        .count();
}

// A worker's buffer for one document's sign words (shortlist_variances).
struct shortlist_words {
    std::vector<uint64_t> words;
};

// A document's sign words, unpacked from its flat record into `words`.
const uint8_t* unpacked_signs(const corpus_shape& shape,
                              const flat_store& flat,
                              size_t doc,
                              const uint8_t* record,
                              std::vector<uint64_t>& words) {
    const size_t count = shape.doc_len(doc);
    words.resize((count * shape.padded_dim + 63) / 64);
    if (count)
        flat.unpack_signs(doc, record, reinterpret_cast<uint8_t*>(words.data()));
    return reinterpret_cast<const uint8_t*>(words.data());
}
}  // namespace

shortlist select(const corpus_shape& shape,
                 const std::vector<size_t>& candidates,
                 const refined& candidate,
                 size_t count,
                 size_t residual_bytes_per_token,
                 trace::query_trace& trace,
                 const adaptive_cut* adaptive,
                 size_t k) {
    shortlist s;
    if (adaptive && k && count > k) {
        const auto start = std::chrono::steady_clock::now();
        const auto top = search::select_shortlist(candidate.scores, k);
        std::vector<size_t> docs(top.size());
        for (size_t j = 0; j < top.size(); ++j)
            docs[j] = candidates[top[j]];
        const auto& flat = adaptive->context().flat;
        const double floor = adaptive->threshold(
            docs, candidate.scores[top.back()], [&](size_t j, std::vector<uint64_t>& words) {
                return unpacked_signs(shape, flat, docs[j], candidate.records[top[j]], words);
            });
        count = 0;
        for (float score : candidate.scores)
            count += score >= floor;
        trace.detail("adaptive_cut_ms", ms_since(start));
    }
    for (size_t i : search::select_shortlist(candidate.scores, count)) {
        s.docs.push_back(candidates[i]);
        s.scores.push_back(candidate.scores[i]);
        s.records.push_back(candidate.records[i]);
        trace.shortlist_bytes += shape.doc_len(candidates[i]) * residual_bytes_per_token;
    }
    trace[trace::stage::kRerank].items = s.docs.size();
    trace.shortlist_ids = s.docs;
    return s;
}

shortlist refine_select(const stage_context& context,
                        const std::vector<size_t>& candidates,
                        size_t count,
                        bool stream,
                        size_t residual_bytes_per_token,
                        trace::query_trace& trace,
                        io::fetch_slot slot,
                        const adaptive_cut* adaptive,
                        size_t k) {
    const auto& shape = context.shape;
    const auto& flat = context.flat;
    count = std::min(count, candidates.size());
    // A record in DRAM stays valid in the loaded file, so only the sign words of records read from
    // SSD are copied when kept.
    const bool resident = flat.resident();

    struct entry {
        float score;
        size_t index;
        std::vector<uint64_t> words;
    };

    // Whether a comes before b in the shortlist: higher score, then lower index
    // (select_shortlist's strict order).
    const auto before = [](const entry& a, const entry& b) {
        return a.score != b.score ? a.score > b.score : a.index < b.index;
    };

    // A buffered top-k per worker, as in selection's reduce. A candidate below the worker's
    // threshold cannot enter its best `count`, since `count` kept candidates beat it. One at or
    // above the threshold is appended, ties too, for the index tie-break. At 2 x count entries the
    // buffer is cut to its best `count` and the threshold rises to the worst kept.
    // Adaptive: the worker's k best scores, a min-heap, set the threshold at loosest below the
    // k-th; entries that fell below it are dropped whenever the buffer doubles.
    struct worker_buffer {
        std::vector<entry> entries;
        float threshold = -std::numeric_limits<float>::infinity();
        std::vector<float> best;
        size_t sweep = 1024;
    };

    if (adaptive && !k)
        adaptive = nullptr;
    const float loosest = adaptive ? float(adaptive->loosest()) : 0.f;
    const auto lower = [](float a, float b) {
        return a > b;
    };
    std::vector<worker_buffer> kept(context.team.size());
    const flat_store::scored_consumer keep =
        [&](size_t i, float score, const uint8_t* record, size_t worker) {
            if (std::isnan(score))
                throw std::runtime_error("NaN compressed score");
            auto& words = kept[worker];
            if (adaptive) {
                if (words.best.size() < k || score > words.best.front()) {
                    if (words.best.size() == k)
                        std::pop_heap(words.best.begin(), words.best.end(), lower),
                            words.best.pop_back();
                    words.best.push_back(score);
                    std::push_heap(words.best.begin(), words.best.end(), lower);
                    if (words.best.size() == k)
                        words.threshold = words.best.front() - loosest;
                }
            }
            if (!count || score < words.threshold)
                return;
            entry item{score, i, {}};
            if (!resident) {
                const size_t doc = candidates[i], tokens = shape.doc_len(doc);
                item.words.resize((tokens * shape.padded_dim + 63) / 64);
                if (tokens)
                    flat.unpack_signs(doc, record, reinterpret_cast<uint8_t*>(item.words.data()));
            }
            words.entries.push_back(std::move(item));
            if (adaptive) {
                if (words.entries.size() >= words.sweep) {
                    std::erase_if(words.entries,
                                  [&](const entry& x) { return x.score < words.threshold; });
                    words.sweep = std::max<size_t>(1024, 2 * words.entries.size());
                }
            } else if (words.entries.size() >= 2 * count) {
                std::nth_element(words.entries.begin(),
                                 words.entries.begin() + (count - 1),
                                 words.entries.end(),
                                 before);
                words.entries.resize(count);
                words.threshold = words.entries[count - 1].score;
            }
        };
    auto& record = trace[trace::stage::kDocFilter];
    const auto fetched = flat.fetch_and_score(context.team,
                                              candidates,
                                              context.tables.refine,
                                              context.tables.objects.data(),
                                              context.num_query_tokens,
                                              stream,
                                              slot,
                                              &keep);
    record.fetch_ms += fetched.metrics.fetch_ms;
    record.blocked_ms += fetched.metrics.blocked_ms;
    record.reads += fetched.metrics.reads;
    record.bytes += fetched.metrics.bytes;
    record.items = candidates.size();
    const auto start = std::chrono::steady_clock::now();
    // The best `count` of the workers' kept entries. The order is strict, so this is
    // select_shortlist's shortlist.
    std::vector<entry> all;
    for (auto& words : kept)
        std::move(words.entries.begin(), words.entries.end(), std::back_inserter(all));
    if (adaptive && all.size() > k) {
        // The k best, best first, give the threshold. The k-th score is the k-th largest of the
        // workers' k best, whose union holds the k best. So the candidates scoring at least that
        // are the k best and any ties with the k-th, and sorting them puts the k best first. They
        // are sorted, not just selected, because the cut samples them by rank: an order that
        // depends on read completion would change the threshold from run to run.
        const auto cut_start = std::chrono::steady_clock::now();
        std::vector<float> heads;
        for (const auto& words : kept)
            heads.insert(heads.end(), words.best.begin(), words.best.end());
        std::nth_element(
            heads.begin(), heads.begin() + (k - 1), heads.end(), std::greater<float>());
        const float kth = heads[k - 1];
        const auto top = std::partition(
            all.begin(), all.end(), [&](const entry& item) { return item.score >= kth; });
        std::sort(all.begin(), top, before);
        std::vector<size_t> docs(k);
        for (size_t j = 0; j < k; ++j)
            docs[j] = candidates[all[j].index];
        const double floor = adaptive->threshold(
            docs, all[k - 1].score, [&](size_t j, std::vector<uint64_t>& words) {
                if (!resident)
                    return reinterpret_cast<const uint8_t*>(all[j].words.data());
                return unpacked_signs(shape, flat, docs[j], flat.resident_record(docs[j]), words);
            });
        all.erase(
            std::partition(
                all.begin() + k, all.end(), [&](const entry& item) { return item.score >= floor; }),
            all.end());
        trace.detail("adaptive_cut_ms", ms_since(cut_start));
    } else {
        if (count < all.size())
            std::nth_element(all.begin(), all.begin() + (count ? count - 1 : 0), all.end(), before);
        all.resize(std::min(count, all.size()));
    }
    std::sort(all.begin(), all.end(), before);
    shortlist s;
    for (auto& item : all) {
        const size_t doc = candidates[item.index];
        s.docs.push_back(doc);
        s.scores.push_back(item.score);
        if (resident)
            s.records.push_back(flat.resident_record(doc));
        else
            s.signs.push_back(std::move(item.words));
        trace.shortlist_bytes += shape.doc_len(doc) * residual_bytes_per_token;
    }
    trace[trace::stage::kRerank].items = s.docs.size();
    trace.shortlist_ids = s.docs;
    trace.detail("shortlist_select_ms", ms_since(start));
    return s;
}

std::vector<double> shortlist_variances(const adaptive_cut& cut, const shortlist& s, size_t count) {
    const auto& context = cut.context();
    count = std::min(count, s.docs.size());
    std::vector<double> v(count);
    context.team.for_each(count, [&](size_t j, size_t worker) {
        auto& words = context.team.local<shortlist_words>(worker).words;
        const uint8_t* signs =
            s.signs.empty()
                ? unpacked_signs(context.shape, context.flat, s.docs[j], s.records[j], words)
                : reinterpret_cast<const uint8_t*>(s.signs[j].data());
        v[j] = cut.variance(signs, context.shape.doc_len(s.docs[j]));
    });
    return v;
}
}  // namespace mars::search
