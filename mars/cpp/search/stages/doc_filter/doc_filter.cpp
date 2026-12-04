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
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

// A worker's buffer for one document's sign words (shortlist_variances).
struct shortlist_words {
    std::vector<uint64_t> words;
};

// A document's sign words, unpacked from its flat record into `words`.
const uint8_t* unpacked_signs(const mvr_index& index,
                              const flat_store& flat,
                              size_t doc,
                              const uint8_t* record,
                              std::vector<uint64_t>& words) {
    const size_t count = index.doc_len(doc);
    words.resize((count * index.padded_dim + 63) / 64);
    if (count)
        flat.unpack_signs(doc, record, reinterpret_cast<uint8_t*>(words.data()));
    return reinterpret_cast<const uint8_t*>(words.data());
}
}  // namespace

refined refine_candidates(const stage_context& c,
                          const std::vector<size_t>& candidates,
                          bool stream,
                          trace::stage_record& record,
                          io::fetch_slot slot) {
    const auto& team = c.team;
    const auto& flat = c.flat;
    const auto& q = c.q;
    const size_t nq = c.nq;
    auto fetched =
        flat.fetch_and_score(team, candidates, q.refine, q.objects.data(), nq, stream, slot);
    record.fetch_ms += fetched.metrics.fetch_ms;
    record.blocked_ms += fetched.metrics.blocked_ms;
    record.reads += fetched.metrics.reads;
    record.bytes += fetched.metrics.bytes;
    record.items = candidates.size();
    return {std::move(fetched.scores), std::move(fetched.records)};
}

void submit_flat(const exec::team& team,
                 const search::flat_store& flat,
                 const std::vector<size_t>& candidates,
                 io::fetch_slot slot,
                 io::fetch_job& job,
                 trace::stage_record& record) {
    if (!flat.reads())
        return;
    const auto start = std::chrono::steady_clock::now();
    job.submit(team, flat.direct_file(), flat.extents(candidates), slot, flat.fetch());
    record.submit_ms += ms_since(start);
}

refined finish_flat(const stage_context& c,
                    const std::vector<size_t>& candidates,
                    io::fetch_slot slot,
                    io::fetch_job& job,
                    trace::stage_record& record) {
    const auto& team = c.team;
    const auto& flat = c.flat;
    const auto& q = c.q;
    const size_t nq = c.nq;
    if (!flat.reads())
        return refine_candidates(c, candidates, true, record, slot);
    const auto score = flat.scorer(q.refine, q.objects.data(), nq);
    refined r;
    r.scores.assign(candidates.size(), 0);
    io::fetch_timing timing;
    job.consume(
        team,
        [&](size_t i, const uint8_t* rec, size_t) { r.scores[i] = score(candidates[i], rec); },
        &timing,
        &r.records);
    record.fetch_ms += timing.fetch_ms;
    record.blocked_ms += timing.blocked_ms;
    record.reads += timing.reads;
    record.bytes += timing.bytes;
    record.items = candidates.size();
    return r;
}

shortlist select(const mvr_index& index,
                 const std::vector<size_t>& candidates,
                 const refined& r,
                 size_t count,
                 size_t residual_bytes_per_token,
                 trace::query_trace& t,
                 const adaptive_cut* adaptive,
                 size_t k) {
    shortlist s;
    if (adaptive && k && count > k) {
        const auto start = std::chrono::steady_clock::now();
        const auto top = search::select_shortlist(r.scores, k);
        std::vector<size_t> docs(top.size());
        for (size_t j = 0; j < top.size(); ++j)
            docs[j] = candidates[top[j]];
        const auto& flat = adaptive->context().flat;
        const double floor = adaptive->threshold(
            docs, r.scores[top.back()], [&](size_t j, std::vector<uint64_t>& w) {
                return unpacked_signs(index, flat, docs[j], r.records[top[j]], w);
            });
        count = 0;
        for (float score : r.scores)
            count += score >= floor;
        t.detail("adaptive_cut_ms", ms_since(start));
    }
    for (size_t i : search::select_shortlist(r.scores, count)) {
        s.docs.push_back(candidates[i]);
        s.scores.push_back(r.scores[i]);
        s.records.push_back(r.records[i]);
        t.shortlist_bytes += index.doc_len(candidates[i]) * residual_bytes_per_token;
    }
    t[trace::stage::rerank].items = s.docs.size();
    t.shortlist_ids = s.docs;
    return s;
}

shortlist refine_select(const stage_context& c,
                        const std::vector<size_t>& candidates,
                        size_t count,
                        bool stream,
                        size_t residual_bytes_per_token,
                        trace::query_trace& t,
                        io::fetch_slot slot,
                        const adaptive_cut* adaptive,
                        size_t k) {
    const auto& index = c.index;
    const auto& flat = c.flat;
    count = std::min(count, candidates.size());
    // A record in DRAM stays valid in the loaded file, so only the sign words of records read from
    // SSD or gathered from the IVF are copied when kept.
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
    std::vector<worker_buffer> kept(c.team.size());
    const flat_store::scored_consumer keep =
        [&](size_t i, float score, const uint8_t* record, size_t worker) {
            if (std::isnan(score))
                throw std::runtime_error("NaN compressed score");
            auto& w = kept[worker];
            if (adaptive) {
                if (w.best.size() < k || score > w.best.front()) {
                    if (w.best.size() == k)
                        std::pop_heap(w.best.begin(), w.best.end(), lower), w.best.pop_back();
                    w.best.push_back(score);
                    std::push_heap(w.best.begin(), w.best.end(), lower);
                    if (w.best.size() == k)
                        w.threshold = w.best.front() - loosest;
                }
            }
            if (!count || score < w.threshold)
                return;
            entry e{score, i, {}};
            if (!resident) {
                const size_t doc = candidates[i], tokens = index.doc_len(doc);
                e.words.resize((tokens * index.padded_dim + 63) / 64);
                if (tokens)
                    flat.unpack_signs(doc, record, reinterpret_cast<uint8_t*>(e.words.data()));
            }
            w.entries.push_back(std::move(e));
            if (adaptive) {
                if (w.entries.size() >= w.sweep) {
                    std::erase_if(w.entries, [&](const entry& x) { return x.score < w.threshold; });
                    w.sweep = std::max<size_t>(1024, 2 * w.entries.size());
                }
            } else if (w.entries.size() >= 2 * count) {
                std::nth_element(
                    w.entries.begin(), w.entries.begin() + (count - 1), w.entries.end(), before);
                w.entries.resize(count);
                w.threshold = w.entries[count - 1].score;
            }
        };
    auto& record = t[trace::stage::doc_filter];
    const auto fetched = flat.fetch_and_score(
        c.team, candidates, c.q.refine, c.q.objects.data(), c.nq, stream, slot, &keep);
    record.fetch_ms += fetched.metrics.fetch_ms;
    record.blocked_ms += fetched.metrics.blocked_ms;
    record.reads += fetched.metrics.reads;
    record.bytes += fetched.metrics.bytes;
    record.items = candidates.size();
    const auto start = std::chrono::steady_clock::now();
    // The best `count` of the workers' kept entries. The order is strict, so this is
    // select_shortlist's shortlist.
    std::vector<entry> all;
    for (auto& w : kept)
        std::move(w.entries.begin(), w.entries.end(), std::back_inserter(all));
    if (adaptive && all.size() > k) {
        // The k best, best first, give the threshold. The k-th score is the k-th largest of the
        // workers' k best, whose union holds the k best. So the candidates scoring at least that
        // are the k best and any ties with the k-th, and sorting them puts the k best first. They
        // are sorted, not just selected, because the cut samples them by rank: an order that
        // depends on read completion would change the threshold from run to run.
        const auto cut_start = std::chrono::steady_clock::now();
        std::vector<float> heads;
        for (const auto& w : kept)
            heads.insert(heads.end(), w.best.begin(), w.best.end());
        std::nth_element(
            heads.begin(), heads.begin() + (k - 1), heads.end(), std::greater<float>());
        const float kth = heads[k - 1];
        const auto top =
            std::partition(all.begin(), all.end(), [&](const entry& e) { return e.score >= kth; });
        std::sort(all.begin(), top, before);
        std::vector<size_t> docs(k);
        for (size_t j = 0; j < k; ++j)
            docs[j] = candidates[all[j].index];
        const double floor =
            adaptive->threshold(docs, all[k - 1].score, [&](size_t j, std::vector<uint64_t>& w) {
                if (!resident)
                    return reinterpret_cast<const uint8_t*>(all[j].words.data());
                return unpacked_signs(index, flat, docs[j], flat.resident_record(docs[j]), w);
            });
        all.erase(std::partition(
                      all.begin() + k, all.end(), [&](const entry& e) { return e.score >= floor; }),
                  all.end());
        t.detail("adaptive_cut_ms", ms_since(cut_start));
    } else {
        if (count < all.size())
            std::nth_element(all.begin(), all.begin() + (count ? count - 1 : 0), all.end(), before);
        all.resize(std::min(count, all.size()));
    }
    std::sort(all.begin(), all.end(), before);
    shortlist s;
    for (auto& e : all) {
        const size_t doc = candidates[e.index];
        s.docs.push_back(doc);
        s.scores.push_back(e.score);
        if (resident)
            s.records.push_back(flat.resident_record(doc));
        else
            s.signs.push_back(std::move(e.words));
        t.shortlist_bytes += index.doc_len(doc) * residual_bytes_per_token;
    }
    t[trace::stage::rerank].items = s.docs.size();
    t.shortlist_ids = s.docs;
    t.detail("shortlist_select_ms", ms_since(start));
    return s;
}

std::vector<double> shortlist_variances(const adaptive_cut& cut, const shortlist& s, size_t count) {
    const auto& c = cut.context();
    count = std::min(count, s.docs.size());
    std::vector<double> v(count);
    c.team.for_each(count, [&](size_t j, size_t worker) {
        auto& words = c.team.local<shortlist_words>(worker).words;
        const uint8_t* signs = s.signs.empty()
                                   ? unpacked_signs(c.index, c.flat, s.docs[j], s.records[j], words)
                                   : reinterpret_cast<const uint8_t*>(s.signs[j].data());
        v[j] = cut.variance(signs, c.index.doc_len(s.docs[j]));
    });
    return v;
}
}  // namespace mars::search
