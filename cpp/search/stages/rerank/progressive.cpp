// Reranking: progressive reranking over the residual's high and low planes (progressive_rerank).
#include "search/stages/rerank/progressive.hpp"
#include <immintrin.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include "core/normal.hpp"
#include "exec/team.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/stages/doc_filter/adaptive_shortlist.hpp"
#include "search/stages/doc_filter/doc_filter.hpp"

namespace mars::search {
namespace {
// A worker's sign words, unpacked from a document's flat record.
struct rerank_signs {
    std::vector<uint64_t> words;
};

// A worker's 8-bit record rebuilt from a document's two planes (progressive_rerank).
struct rerank_rebuilt {
    std::vector<uint8_t> bytes;
};

// A worker's winning tokens and document factors (the covariance bound).
struct cov_scratch {
    std::vector<int32_t> winner;
    std::vector<float> factors;
};

// Unpacks document doc's sign words from its flat record into `words`.
const uint8_t* signs_from_flat(const corpus_shape& shape,
                               const search::flat_store& flat,
                               size_t doc,
                               const uint8_t* record,
                               std::vector<uint64_t>& words) {
    const size_t count = shape.doc_len(doc);
    words.resize((count * shape.padded_dim + 63) / 64);
    if (count)
        flat.unpack_signs(doc, record, reinterpret_cast<uint8_t*>(words.data()));
    return reinterpret_cast<const uint8_t*>(words.data());
}

// Document j's sign words: kept by the shortlist (refine_select), or unpacked from its flat record.
const uint8_t* signs_of(const corpus_shape& shape,
                        const search::flat_store& flat,
                        const shortlist& best,
                        size_t j,
                        std::vector<uint64_t>& words) {
    if (!best.signs.empty())
        return reinterpret_cast<const uint8_t*>(best.signs[j].data());
    return signs_from_flat(shape, flat, best.docs[j], best.records[j], words);
}

}  // namespace

namespace {
// A worker's running largest lower bounds of the high-plane records it has consumed (keep_high).
struct running_lows {
    std::vector<float> heap;  // min-heap of the largest lower bounds seen, at most k
    // With the per-decision rule, the same at the full decision width (score - z' sigma), for
    // keep_high's drop test.
    std::vector<float> strict;
};

// A worker's early low-plane reads (progressive_bounds::early): the largest m lower and k + 1 upper
// bounds of the high-plane records it has consumed (the k largest lower bounds are running_lows),
// the thresholds estimated from them, the documents it may still read early (`arrived`) and the
// batch not yet sent (`pending`).
struct early_state {
    std::vector<float> m_lows, k_highs;  // min-heaps: at most m lower bounds, k + 1 upper bounds
    std::vector<size_t> arrived, pending;
    // Records consumed, the worker's share of the shortlist, and the record count of the next
    // estimate.
    size_t seen = 0, share = 0, next = 0;
    size_t gate = 0;      // records consumed before the first estimate (kEarlyGate of the share)
    size_t arriving = 0;  // the document being consumed (its codes are kept after the check)
    float tau_k = 0, above_k = 0, tau_m = 0;
    bool full = false;
};

constexpr size_t kEarlyBatch = 8;   // documents per early submission
constexpr size_t kEarlyEvery = 16;  // records between threshold estimates
constexpr double kEarlyGate = 0.5;  // share of a worker's records consumed before it reads early

// The r-th largest of a heap's values (1 <= r <= size).
float rth_largest(const std::vector<float>& heap, size_t r) {
    std::vector<float> v(heap);
    std::nth_element(v.begin(), v.begin() + (r - 1), v.end(), std::greater<float>());
    return v[r - 1];
}

// Each worker's arena for early reads: this fraction of its share of the shortlist's low-plane
// bytes, well above the share of documents that usually read their low plane, and at least
// kEarlyBatch of the largest records. Reads beyond it wait for the decision.
constexpr double kEarlyCapacity = 0.3;

// Keeps the `cap` largest values in a min-heap.
void push_bounded(std::vector<float>& heap, size_t cap, float v) {
    const auto greater = std::greater<float>();
    if (!cap)
        return;
    if (heap.size() < cap) {
        heap.push_back(v);
        std::push_heap(heap.begin(), heap.end(), greater);
    } else if (v > heap.front()) {
        std::pop_heap(heap.begin(), heap.end(), greater);
        heap.back() = v;
        std::push_heap(heap.begin(), heap.end(), greater);
    }
}

}  // namespace

progressive_rerank::progressive_rerank(const stage_context& context,
                                       const shortlist& best,
                                       const residual_store& high,
                                       const residual_store& low,
                                       progressive_bounds bounds,
                                       size_t k,
                                       size_t m,
                                       progressive_arena& arena)
    : context_(context),
      best_(best),
      high_(high),
      low_(low),
      bounds_(bounds),
      k_(k),
      m_(m),
      n_(best.docs.size()),
      arena_(arena),
      exact_(best.docs.size(), -std::numeric_limits<float>::infinity()) {
    if (high.residual_bits() != 4 || low.residual_bits() != 4 ||
        context.residual.residual_bits() != 8)
        throw std::invalid_argument(
            "progressive reranking: 4-bit planes of an 8-bit residual tier");
    if (!n_)
        return;
    // The high plane's score S: its 4-bit query objects (low-plane values at their midpoint).
    const size_t dim = context.shape.padded_dim;
    for (size_t i = 0; i < context.num_query_tokens; ++i) {
        float* row = const_cast<float*>(context.tables.rotated.data() + i * dim);
        point_.emplace_back(row, dim, size_t(4));
    }
    // The query's rerank layout (query prep) quantizes the same rows, so the high plane's is a copy
    // with 4-bit centering. With an int8 high-plane query (the hybrid's high-plane kernel amx8) it is
    // built on its own.
    prepared_ =
        (context.tables.rerank()
             ? high_.prepare_rerank_from(
                   *context.tables.rerank(), point_.data(), context.num_query_tokens, layout_)
             : high_.prepare_rerank(point_.data(), context.num_query_tokens, layout_))
            ? &layout_
            : nullptr;
    const bool int8_query = prepared_ && layout_.query_bits == 8;
    if (!(bounds.confidence > 0.5 && bounds.confidence < 1))
        throw std::invalid_argument("progressive reranking: C_low must be in (0.5, 1)");
    z_decision_ = normal_quantile(bounds.confidence);
    bounds_.z = z_decision_ / std::sqrt(2.0);  // the intervals of the early reads
    if (!kernels::residual_has_argmax(high_.kernel()))
        throw std::invalid_argument(
            "progressive reranking's covariance bound needs a rerank kernel with an argmax form: blocked, vnni, amx or "
            "amx8");
    sigma_.resize(n_);
    // V per unit factor^2. With the 4-bit planes, the high plane's factor is 16 f8 and the dropped
    // low-plane values are uniform on 0..15 (variance 21.25), so V = 21.25 / 256 (q_i . q_k). An
    // int8 high-plane query (step s per query token: the token's largest |q| / 127) adds each
    // token's rounding variance on the diagonal. Each pair's rounding error is f4 sum_d e_d c_d,
    // with e_d uniform on +-s/2 and c_d the 4-bit plane's integer code 16 sign + 4-bit code
    // (0..31): variance s^2 dim E[c^2] / 12, with E[c^2] = 31 * 63 / 6 for uniform codes,
    // independent across query tokens. A 16-bit query's step is 256 times smaller, and its rounding
    // is ignored.
    const double unit = (16.0 * 16.0 - 1) / 12 / 256;
    // The query's Gram matrix (query_tables::gram, float), shared with the adaptive shortlist.
    cov_lanes_ = (context.num_query_tokens + 15) / 16 * 16;
    if (context.tables.gram_lanes != cov_lanes_ ||
        context.tables.gram.size() != context.num_query_tokens * cov_lanes_)
        throw std::logic_error(
            "progressive reranking: the query's Gram matrix is not prepared (prepare_refine_tables)");
    cov_.resize(context.num_query_tokens * cov_lanes_);
    for (size_t x = 0; x < cov_.size(); ++x)
        cov_[x] = float(unit * double(context.tables.gram[x]));
    if (int8_query)
        for (size_t i = 0; i < context.num_query_tokens; ++i) {
            const double step = layout_.scale[i], top = 31;
            cov_[i * cov_lanes_ + i] += float(step * step * double(dim) * top * (2 * top + 1) / 72);
        }
    mid_.resize(n_);
    lo_.resize(n_);
    hi_.resize(n_);
    high_records_.assign(n_, nullptr);
    dropped_.assign(n_, 0);
    // Early reads in the hybrid placement: both planes read from SSD and the flat tier in DRAM.
    early_on_ = !high_.resident() && !low_.resident() && context.flat.resident();
}

// 1. Document j's interval from its high-plane record `rec` (nullptr for an empty document): the
// high-plane score S and sigma_d.
void progressive_rerank::bound(size_t j, const uint8_t* rec, size_t worker) {
    const auto& shape = context_.shape;
    const size_t dim = shape.padded_dim;
    const size_t factor_at = shape.doc_len(best_.docs[j]) * dim / 2;
    auto& words = context_.team.local<rerank_signs>(worker).words;
    const uint8_t* signs = signs_of(shape, context_.flat, best_, j, words);
    // The high-plane score and winners from one pass, then sigma_d from V.
    auto& scratch = context_.team.local<cov_scratch>(worker);
    const size_t count = shape.doc_len(best_.docs[j]);
    scratch.winner.resize(context_.num_query_tokens);
    scratch.factors.resize(count);
    float score;
    if (!high_.score_signed_argmax(best_.docs[j],
                                   rec,
                                   signs,
                                   point_.data(),
                                   context_.num_query_tokens,
                                   prepared_,
                                   scratch.winner.data(),
                                   score))
        throw std::invalid_argument(
            "progressive reranking's covariance bound needs a rerank kernel with an argmax form (blocked, vnni, amx)");
    if (count)
        std::memcpy(scratch.factors.data(), rec + factor_at, count * sizeof(float));
    const float var = count ? kernels::residual_cov_variance(scratch.winner.data(),
                                                             scratch.factors.data(),
                                                             cov_.data(),
                                                             context_.num_query_tokens,
                                                             cov_lanes_)
                            : 0.f;
    sigma_[j] = std::sqrt(std::max(0.f, var));
    const float half = float(bounds_.z * sigma_[j]);
    lo_[j] = score - half, mid_[j] = score, hi_[j] = score + half;
}

// The consumer of the high-plane reads: bounds each document and keeps the codes it may still
// need. Records arrive in a reused read buffer (the tier's read window, or a read slot that later
// queries reuse), so the code bytes of every document that may still be needed are copied into
// the arena: count x dim / 2 bytes, plus the count factors when the low plane is codes-only (the
// 8-bit record's factors are rebuilt from them). Step 3 then rebuilds records without holding a
// buffer of every page-aligned high-plane read of the shortlist, which would add to the memory
// per query in flight. A document whose upper bound is below the k-th largest lower bound its
// worker has seen so far is below the final k-th largest lower bound too (that only rises), so it
// is out in step 2 and its codes are not kept. The arena is a bump pointer over uninitialized
// memory, so pages a query does not use are never touched.
io::fetch_consumer progressive_rerank::keep_high() {
    const auto& team = context_.team;
    const size_t half = context_.shape.padded_dim / 2,
                 kept = half + (low_.scales() ? 0 : sizeof(float));  // per token
    size_t total = 0;
    for (size_t j = 0; j < n_; ++j)
        total += context_.shape.doc_len(best_.docs[j]) * kept;
    if (arena_.bytes < total)
        arena_.data.reset(new uint8_t[total]), arena_.bytes = total;
    used_ = 0;
    for (size_t w = 0; w < team.size(); ++w) {
        auto& lows = team.local<running_lows>(w);
        lows.heap.clear(), lows.strict.clear();
    }
    return [this, kept, keep_k = std::min(k_, n_)](size_t j, const uint8_t* rec, size_t worker) {
        bound(j, rec, worker);
        auto& lows = context_.team.local<running_lows>(worker);
        auto& heap = lows.heap;
        const auto greater = std::greater<float>();
        // Out (its codes not kept) when k documents' lower bounds lie above its upper bound. With
        // the per-decision rule the bounds take the full width z' sigma, so each of the k is above
        // it by z' (sigma_x + sigma_j) >= z' sqrt(sigma_x^2 + sigma_j^2): the decision's confidence
        // against every one of them. The early reads keep the z' / sqrt(2) intervals (heap).
        bool out = false;
        if (z_decision_ > 0) {
            const float w = float(z_decision_) * sigma_[j], lo = mid_[j] - w, hi = mid_[j] + w;
            auto& strict = lows.strict;
            out = keep_k && strict.size() == keep_k && hi < strict.front();
            if (strict.size() < keep_k) {
                strict.push_back(lo);
                std::push_heap(strict.begin(), strict.end(), greater);
            } else if (keep_k && lo > strict.front()) {
                std::pop_heap(strict.begin(), strict.end(), greater);
                strict.back() = lo;
                std::push_heap(strict.begin(), strict.end(), greater);
            }
        } else {
            out = keep_k && heap.size() == keep_k && hi_[j] < heap.front();
        }
        const bool early = early_.begun();
        // The interval rule's drop test, or the early reads' thresholds.
        if (z_decision_ == 0 || early) {
            if (heap.size() < keep_k) {
                heap.push_back(lo_[j]);
                std::push_heap(heap.begin(), heap.end(), greater);
            } else if (keep_k && lo_[j] > heap.front()) {
                std::pop_heap(heap.begin(), heap.end(), greater);
                heap.back() = lo_[j];
                std::push_heap(heap.begin(), heap.end(), greater);
            }
        }
        if (early)
            early_arrival(j, worker, out || !rec);
        if (out)
            dropped_[j] = 1;
        if (!rec || out)
            return;  // high_records_[j] stays nullptr: out
        // With early reads, a document checked against the estimated thresholds, not read early,
        // and with its upper bound below the estimated k-th lower bound rarely needs its low plane.
        // Its codes are not kept; if the decision needs it, read_low_early reads its high plane
        // again with its low plane. Kept: documents read early, those above that estimate (a later
        // estimate may still read them early), those that arrive before the worker's first
        // estimate (not checked yet), and all once the early arena is spent.
        if (early) {
            const auto& early = context_.team.local<early_state>(worker);
            if (!issued_[j] && !early.full && early.next > early.gate && hi_[j] < early.tau_k)
                return;
        }
        const size_t bytes = context_.shape.doc_len(best_.docs[j]) * kept;
        uint8_t* dst = arena_.data.get() + used_.fetch_add(bytes, std::memory_order_relaxed);
        std::memcpy(dst, rec, bytes);
        high_records_[j] = dst;
    };
}

// The high plane in DRAM: every document bounded from its record, which stays in place.
void progressive_rerank::score_high_resident() {
    context_.team.for_each(n_, [&](size_t j, size_t worker) {
        high_records_[j] = high_.resident_document(best_.docs[j]);
        bound(j, high_records_[j], worker);
    });
}

// Adds one round of reads to the stage's record.
void progressive_rerank::add(trace::stage_record& record, const io::fetch_timing& timing) {
    record.fetch_ms += timing.fetch_ms, record.blocked_ms += timing.blocked_ms;
    record.reads += timing.reads, record.bytes += timing.bytes;
}

void progressive_rerank::read_high(bool stream,
                                   trace::stage_record& record,
                                   trace::query_trace* trace) {
    if (!n_)
        return;
    if (high_.resident())
        return score_high_resident();
    if (early_on_)
        begin_early();
    io::fetch_timing timing;
    io::fetch_batch(context_.team,
                    high_.direct_file(),
                    high_.extents(best_.docs),
                    io::fetch_slot::kResidual,
                    high_.fetch(),
                    stream,
                    keep_high(),
                    &timing);
    add(record, timing);
    if (trace)
        trace->detail("progressive_high_ms", timing.fetch_ms),
            trace->detail("progressive_high_blocked_ms", timing.blocked_ms);
}

// Early reads (progressive_bounds::early): each worker's arena and running bounds, set up before
// the high plane is read.
void progressive_rerank::begin_early() {
    const auto& team = context_.team;
    // The low plane's read bytes from the documents' lengths: the grouped planes put each document
    // on the fewest 4 KiB pages (residual_store's open checks it), which its page-aligned read
    // spans exactly, so the budget needs no extents (a location lookup per shortlisted document).
    const size_t per_token = low_.bytes_per_token(), page = 4096;
    size_t total = 0, largest = 0;
    for (size_t j = 0; j < n_; ++j) {
        const size_t bytes =
            (context_.shape.doc_len(best_.docs[j]) * per_token + page - 1) / page * page;
        total += bytes, largest = std::max(largest, bytes);
    }
    const size_t workers = team.size(), share = (n_ + workers - 1) / workers;
    const size_t capacity =
        std::max(size_t(kEarlyCapacity * double(total) / double(workers)), kEarlyBatch * largest);
    early_.begin(team, low_.direct_file(), io::fetch_slot::kResidualAlt, low_.fetch(), capacity);
    issued_.assign(n_, 0);
    kk_ = std::min(k_, n_), mm_ = std::min(std::max<size_t>(m_, 1), kk_);
    for (size_t w = 0; w < workers; ++w) {
        auto& early = team.local<early_state>(w);
        early.m_lows.clear(), early.k_highs.clear(), early.arrived.clear(), early.pending.clear();
        early.seen = 0, early.share = share, early.gate = size_t(kEarlyGate * double(share)),
        early.next = early.gate, early.full = false;
    }
}

// One high-plane record consumed on `worker`: its bounds join the worker's largest ones. Once the
// worker has consumed kEarlyGate of its share, the final thresholds are estimated every
// kEarlyEvery records (an increasing partial top-k: with a fraction f of the shortlist consumed,
// the final r-th largest bound is estimated by the ceil(r f)-th largest consumed so far, as records
// arrive in an order unrelated to their scores), and every consumed document is checked against
// them. Between estimates, each new document is checked.
void progressive_rerank::early_arrival(size_t j, size_t worker, bool out) {
    auto& early = context_.team.local<early_state>(worker);
    early.arriving = j;
    ++early.seen;
    push_bounded(early.m_lows, mm_, lo_[j]);
    push_bounded(early.k_highs, kk_ + 1, hi_[j]);
    if (early.full)
        return;
    if (!out)
        early.arrived.push_back(j);
    if (early.seen < early.next) {
        if (!out && early.next > early.gate)
            early_consider(j, worker);
    } else {
        const double f = double(early.seen) / double(n_);
        const auto& lows = context_.team.local<running_lows>(worker).heap;
        auto rank = [&](size_t r, size_t have) {
            return std::clamp<size_t>(size_t(std::ceil(double(r) * f)), 1, have);
        };
        early.tau_k = lows.empty() ? -std::numeric_limits<float>::infinity()
                                   : rth_largest(lows, rank(kk_, lows.size()));
        early.above_k = rth_largest(early.k_highs, rank(kk_ + 1, early.k_highs.size()));
        early.tau_m = rth_largest(early.m_lows, rank(mm_, early.m_lows.size()));
        early.next = early.seen + kEarlyEvery;
        for (size_t a : early.arrived)
            early_consider(a, worker);
    }
    if (early.pending.size() >= kEarlyBatch)
        early_flush(worker);
}

// Whether document j is read early, by the estimated thresholds: it may reach the top m, or its
// interval spans the k-th largest lower and (k+1)-th largest upper bound.
void progressive_rerank::early_consider(size_t j, size_t worker) {
    if (issued_[j])
        return;
    auto& early = context_.team.local<early_state>(worker);
    if (j != early.arriving && !high_records_[j])
        return;  // its codes were not kept (keep_high): read after the decision
    const bool read = hi_[j] >= early.tau_m || (hi_[j] >= early.tau_k && lo_[j] <= early.above_k);
    if (read)
        issued_[j] = 1, early.pending.push_back(j);
}

// Sends the worker's pending early reads. When the arena is spent, they are left to the decision
// and the worker stops reading early.
void progressive_rerank::early_flush(size_t worker) {
    auto& early = context_.team.local<early_state>(worker);
    if (early.pending.empty())
        return;
    if (!early_.add(context_.team, worker, low_.extents(docs_of(early.pending)), early.pending)) {
        for (size_t j : early.pending)
            issued_[j] = 0;
        early.full = true;  // the arena is spent: the rest wait for the decision
    }
    early.pending.clear();
}

// 2. Which documents read their low plane. Out: upper bound below the k-th largest lower bound
// (cannot reach the top k). Certain: lower bound above the (k+1)-th largest upper bound (in the
// top k whatever the low bits say). Every document that is neither out nor certain reads its low
// plane (it may cross rank k), and so does every document that may reach the top m (upper bound
// at least the m-th largest lower bound), so ranks 1..m come in exact 8-bit order. A certain
// document outside that band keeps its 4-bit estimate (the high plane's score): it is in the top
// k, ranked among ranks m+1..k by that estimate. m >= k: every document that may reach the top k
// reads its low plane (the 8-bit rerank's list, in its order).
void progressive_rerank::decide(trace::query_trace& trace) {
    const size_t kk = std::min(k_, n_), mm = std::min(std::max<size_t>(m_, 1), kk);
    auto kth = [&](const std::vector<float>& v, size_t r) {  // r-th largest
        std::vector<float> sorted(v);
        std::nth_element(
            sorted.begin(), sorted.begin() + (r - 1), sorted.end(), std::greater<float>());
        return sorted[r - 1];
    };
    tau_k_ = n_ > kk ? kth(lo_, kk) : -std::numeric_limits<float>::infinity();
    above_k_ = n_ > kk ? kth(hi_, kk + 1) : -std::numeric_limits<float>::infinity();
    tau_m_ = kth(lo_, mm);
    kk_ = kk, mm_ = mm;
    size_t kept_estimates = 0;
    {  // the per-decision rule (progressive_bounds::confidence)
        std::vector<size_t> order(n_);
        std::iota(order.begin(), order.end(), size_t(0));
        std::sort(order.begin(), order.end(), [&](size_t x, size_t y) {
            return mid_[x] > mid_[y] || (mid_[x] == mid_[y] && x < y);
        });
        const size_t ref_k = order[kk - 1], ref_m = order[mm - 1],
                     ref_k1 = n_ > kk ? order[kk] : n_;
        auto apart = [&](size_t hi, size_t lo) {  // S_hi above S_lo with the decision's confidence
            return double(mid_[hi]) - mid_[lo] >
                   z_decision_ *
                       std::sqrt(double(sigma_[hi]) * sigma_[hi] + double(sigma_[lo]) * sigma_[lo]);
        };
        size_t dropped_in_doubt = 0;
        for (size_t j = 0; j < n_; ++j) {
            if (n_ > kk && j != ref_k && apart(ref_k, j))
                continue;  // out: -infinity
            // Codes dropped while streaming (keep_high): k documents lie above it by
            // z' (sigma_x + sigma_j) >= z' sqrt(sigma_x^2 + sigma_j^2), each with at least the
            // decision's confidence. The comparison with ref_k alone may still call it in doubt,
            // but its record cannot be rebuilt, so it is out.
            if (dropped_[j]) {
                ++dropped_in_doubt;
                continue;
            }
            const bool certain = n_ <= kk || (j != ref_k1 && apart(j, ref_k1));
            const bool lead = j == ref_m || !apart(ref_m, j);
            if (!certain || mm == kk || lead)
                need_.push_back(j);
            else
                exact_[j] = mid_[j], ++kept_estimates;
        }
        trace.detail("progressive_low_docs", double(need_.size()));
        trace.detail("progressive_kept_estimates", double(kept_estimates));
        trace.detail("progressive_dropped_in_doubt", double(dropped_in_doubt));
        trace.detail("progressive_codes_kept_mb",
                     double(used_.load(std::memory_order_relaxed)) / 1e6);
    }
}

// 3. The low plane of the documents that need it: their 8-bit records rebuilt and scored with
// the 8-bit scorer (c.residual).
void progressive_rerank::score_into(std::vector<float>& into,
                                    size_t j,
                                    const uint8_t* low_rec,
                                    size_t worker) {
    const auto& shape = context_.shape;
    const size_t dim = shape.padded_dim, count = shape.doc_len(best_.docs[j]);
    auto& words = context_.team.local<rerank_signs>(worker).words;
    auto& bytes = context_.team.local<rerank_rebuilt>(worker).bytes;
    bytes.resize(count * (dim + sizeof(float)));
    if (count)
        residual_plane_record(high_records_[j], low_rec, count, dim, bytes.data(), low_.scales());
    into[j] = context_.residual.score_signed(best_.docs[j],
                                             bytes.data(),
                                             signs_of(shape, context_.flat, best_, j, words),
                                             context_.tables.residual.data(),
                                             context_.num_query_tokens,
                                             context_.tables.rerank());
}

std::vector<size_t> progressive_rerank::docs_of(const std::vector<size_t>& which) const {
    std::vector<size_t> docs(which.size());
    for (size_t i = 0; i < which.size(); ++i)
        docs[i] = best_.docs[which[i]];
    return docs;
}

void progressive_rerank::score_low_resident() {
    context_.team.for_each(need_.size(), [&](size_t i, size_t worker) {
        score_into(exact_, need_[i], low_.resident_document(best_.docs[need_[i]]), worker);
    });
}

void progressive_rerank::read_low(bool stream,
                                  trace::stage_record& record,
                                  trace::query_trace& trace,
                                  io::fetch_slot slot) {
    if (!n_)
        return;
    decide(trace);
    if (low_.resident())
        return score_low_resident();
    if (early_.begun())
        return read_low_early(record, trace, slot);
    if (need_.empty())
        return;
    io::fetch_timing timing;
    io::fetch_batch(
        context_.team,
        low_.direct_file(),
        low_.extents(docs_of(need_)),
        slot,
        low_.fetch(),
        stream,
        [&](size_t i, const uint8_t* rec, size_t worker) {
            score_into(exact_, need_[i], rec, worker);
        },
        &timing);
    add(record, timing);
    trace.detail("progressive_low_ms", timing.fetch_ms),
        trace.detail("progressive_low_blocked_ms", timing.blocked_ms);
}

// The low plane with early reads: the documents the decision needs that were not sent early are
// read now (submitted before the early reads are consumed, so the two overlap). Early reads the
// decision does not need are dropped.
void progressive_rerank::read_low_early(trace::stage_record& record,
                                        trace::query_trace& trace,
                                        io::fetch_slot slot) {
    const auto& team = context_.team;
    const auto start = std::chrono::steady_clock::now();
    for (size_t w = 0; w < team.size(); ++w) {  // batches never sent
        auto& early = team.local<early_state>(w);
        for (size_t j : early.pending)
            issued_[j] = 0;
        early.pending.clear();
    }
    std::vector<uint8_t> needed(n_, 0);
    std::vector<size_t> late;
    for (size_t j : need_) {
        needed[j] = 1;
        if (!issued_[j])
            late.push_back(j);
    }
    size_t sent = 0;
    for (uint8_t i : issued_)
        sent += i;
    std::vector<size_t> rehigh;  // late documents whose high-plane codes keep_high did not keep
    for (size_t j : late)
        if (!high_records_[j])
            rehigh.push_back(j);
    io::fetch_job job, high_job;
    if (!late.empty())
        job.submit(team, low_.direct_file(), low_.extents(docs_of(late)), slot, low_.fetch());
    if (!rehigh.empty())
        high_job.submit(team,
                        high_.direct_file(),
                        high_.extents(docs_of(rehigh)),
                        io::fetch_slot::kResidualAlt2,
                        high_.fetch());
    io::fetch_timing early_timing, late_timing, high_timing;
    early_.consume(
        team,
        [&](size_t j, const uint8_t* rec, size_t worker) {
            if (needed[j])
                score_into(exact_, j, rec, worker);
        },
        &early_timing);
    add(record, early_timing);
    if (!rehigh.empty()) {  // their codes into the arena, as keep_high keeps them
        const size_t kept = context_.shape.padded_dim / 2 + (low_.scales() ? 0 : sizeof(float));
        high_job.consume(
            team,
            [&](size_t i, const uint8_t* rec, size_t) {
                const size_t bytes = context_.shape.doc_len(best_.docs[rehigh[i]]) * kept;
                uint8_t* dst =
                    arena_.data.get() + used_.fetch_add(bytes, std::memory_order_relaxed);
                std::memcpy(dst, rec, bytes);
                high_records_[rehigh[i]] = dst;
            },
            &high_timing);
        add(record, high_timing);
    }
    if (!late.empty()) {
        job.consume(
            team,
            [&](size_t i, const uint8_t* rec, size_t worker) {
                score_into(exact_, late[i], rec, worker);
            },
            &late_timing);
        add(record, late_timing);
    }
    trace.detail("progressive_early_docs", double(sent));
    trace.detail("progressive_early_used", double(need_.size() - late.size()));
    trace.detail("progressive_late_docs", double(late.size()));
    trace.detail("progressive_late_rehigh", double(rehigh.size()));
    trace.detail("progressive_low_ms",  // from the end of the high plane's reads
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                     .count());
    trace.detail("progressive_low_blocked_ms", early_timing.blocked_ms + late_timing.blocked_ms);
}

// The final scores: the 8-bit scores of the documents that read their low plane, the high plane's
// estimates of the rest, -infinity for the documents out.
std::vector<float> progressive_rerank::scores(bool, trace::query_trace&, io::fetch_slot) {
    return std::move(exact_);
}

std::vector<float> rerank_progressive(const stage_context& context,
                                      const shortlist& best,
                                      const residual_store& high,
                                      const residual_store& low,
                                      progressive_bounds bounds,
                                      size_t k,
                                      size_t m,
                                      bool stream,
                                      trace::stage_record& record,
                                      trace::query_trace& trace) {
    thread_local progressive_arena arena;  // per lane thread; reused across queries
    progressive_rerank progressive(context, best, high, low, bounds, k, m, arena);
    progressive.read_high(stream, record, &trace);
    progressive.read_low(stream, record, trace);
    return progressive.scores(stream, trace);
}

}  // namespace mars::search
