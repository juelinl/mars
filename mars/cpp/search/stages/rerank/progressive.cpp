// Reranking: plain residual scoring of the shortlist (rerank_shortlist, submit_residual,
// finish_residual) and progressive reranking over the high and low planes (progressive_rerank),
// with the error-model dumps.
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
const uint8_t* signs_from_flat(const mvr_index& index,
                               const search::flat_store& flat,
                               size_t doc,
                               const uint8_t* record,
                               std::vector<uint64_t>& words) {
    const size_t count = index.doc_len(doc);
    words.resize((count * index.padded_dim + 63) / 64);
    if (count)
        flat.unpack_signs(doc, record, reinterpret_cast<uint8_t*>(words.data()));
    return reinterpret_cast<const uint8_t*>(words.data());
}

// Document j's sign words: kept by the shortlist (refine_select), or unpacked from its flat record.
const uint8_t* signs_of(const mvr_index& index,
                        const search::flat_store& flat,
                        const shortlist& best,
                        size_t j,
                        std::vector<uint64_t>& words) {
    if (!best.signs.empty())
        return reinterpret_cast<const uint8_t*>(best.signs[j].data());
    return signs_from_flat(index, flat, best.docs[j], best.records[j], words);
}

// The error models' dump files (open_dumps; --dump-shortlist / --dump-intervals), null when off.
FILE* shortlist_dump = nullptr;
FILE* interval_dump = nullptr;

// --dump-shortlist (residual tier in DRAM, 8-bit rerank, one lane), for fitting the adaptive
// shortlist's error model (the refinement score's error against sqrt(V); Figure 7). Per query: a
// header {magic KRD1, documents, nq}, then per shortlisted document, in refinement order, its id,
// token count, refinement score, 8-bit score, NaN (a column kept for the format) and V as the
// deployed adaptive shortlist computes it (shortlist_variances: the refinement's int8 query and
// the winner kernel).
FILE* kr_file() {
    return shortlist_dump;
}

std::mutex kr_mutex;
}  // namespace

void open_dumps(const std::string& shortlist, const std::string& intervals) {
    auto open = [](const std::string& path, const char* flag) -> FILE* {
        if (path.empty())
            return nullptr;
        FILE* f = std::fopen(path.c_str(), "wb");
        if (!f)
            throw std::runtime_error(std::string(flag) + ": cannot write " + path);
        return f;
    };
    shortlist_dump = open(shortlist, "--dump-shortlist");
    interval_dump = open(intervals, "--dump-intervals");
}

std::vector<float> rerank_shortlist(const stage_context& c,
                                    const shortlist& best,
                                    bool stream,
                                    trace::stage_record& record) {
    const auto& team = c.team;
    const auto& index = c.index;
    const auto& flat = c.flat;
    const auto& residual = c.residual;
    const auto& q = c.q;
    const size_t nq = c.nq;
    const auto& docs = best.docs;
    if (residual.resident()) {
        std::vector<float> exact(docs.size());
        const bool kr = kr_file() && best.scores.size() == docs.size();
        std::vector<double> kr_v;
        if (kr) {
            const adaptive_cut cut(c, adaptive_rule{});  // V only
            kr_v = shortlist_variances(cut, best, docs.size());
        }
        const size_t ahead = residual.prefetch(), per_token = residual.bytes_per_token();
        team.for_each(docs.size(), [&](size_t j, size_t worker) {
            if (ahead && j + ahead < docs.size()) {  // the record `ahead` documents on, to L2
                const auto* p =
                    reinterpret_cast<const char*>(residual.resident_document(docs[j + ahead]));
                const size_t bytes = index.doc_len(docs[j + ahead]) * per_token + 64;
                // One prefetch per 64-byte cache line; _MM_HINT_T1 requests the line into L2, not
                // L1.
                for (size_t b = 0; p && b < bytes; b += 64)
                    _mm_prefetch(p + b, _MM_HINT_T1);
            }
            auto& words = team.local<rerank_signs>(worker).words;
            const uint8_t* signs = signs_of(index, flat, best, j, words);
            exact[j] = residual.score_signed(docs[j],
                                             residual.resident_document(docs[j]),
                                             signs,
                                             q.residual.data(),
                                             nq,
                                             q.rerank());
        });
        if (kr) {
            const uint32_t meta[3] = {0x4b524431u, uint32_t(docs.size()), uint32_t(nq)};
            std::lock_guard<std::mutex> lock(kr_mutex);
            FILE* f = kr_file();
            std::fwrite(meta, sizeof meta, 1, f);
            for (size_t j = 0; j < docs.size(); ++j) {
                const uint32_t ids[2] = {uint32_t(docs[j]), uint32_t(index.doc_len(docs[j]))};
                const float v[4] = {best.scores[j],
                                    exact[j],
                                    std::numeric_limits<float>::quiet_NaN(),
                                    float(kr_v[j])};
                std::fwrite(ids, sizeof ids, 1, f);
                std::fwrite(v, sizeof v, 1, f);
            }
            std::fflush(f);
        }
        return exact;
    }
    const search::residual_store::sign_source from_flat = [&](size_t j,
                                                              std::vector<uint64_t>& words) {
        return signs_of(index, flat, best, j, words);
    };
    search::residual_store::batch_metrics batch;
    auto exact = residual.score_batch_direct(
        team, docs, q.residual.data(), nq, stream, &batch, &from_flat, q.rerank());
    record.fetch_ms += batch.fetch_ms;
    record.blocked_ms += batch.blocked_ms;
    record.reads += batch.reads;
    record.bytes += batch.bytes;
    return exact;
}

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
    size_t gate = 0;      // records consumed before the first estimate (early_gate of the share)
    size_t arriving = 0;  // the document being consumed (its codes are kept after the check)
    float tau_k = 0, above_k = 0, tau_m = 0;
    bool full = false;
};

constexpr size_t early_batch = 8;   // documents per early submission
constexpr size_t early_every = 16;  // records between threshold estimates
constexpr double early_gate = 0.5;  // share of a worker's records consumed before it reads early

// The r-th largest of a heap's values (1 <= r <= size).
float rth_largest(const std::vector<float>& heap, size_t r) {
    std::vector<float> v(heap);
    std::nth_element(v.begin(), v.begin() + (r - 1), v.end(), std::greater<float>());
    return v[r - 1];
}

// Each worker's arena for early reads: this fraction of its share of the shortlist's low-plane
// bytes, well above the share of documents that usually read their low plane, and at least
// early_batch of the largest records. Reads beyond it wait for the decision.
constexpr double early_capacity = 0.3;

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

// --dump-intervals (--progressive on --progressive-split 4 --progressive-audit, one lane), for
// fitting progressive reranking's error model. Per query: its tokens' z = 1 pair widths
// sqrt(21.25) |q_i|_2 and its Gram matrix; per shortlisted document and query token, the high
// plane's winning token, its score, factor and 8-bit score, the 8-bit maximum, and the per-token
// interval endpoints max_t (s4 -+ z width_i f_t) at each z of the grid below.
constexpr float cov_z[] = {0.25f, 0.5f, 0.75f, 1.f, 1.5f, 2.f, 2.5f, 3.f};
constexpr size_t cov_nz = sizeof(cov_z) / sizeof(cov_z[0]), cov_per_token = 5 + 2 * cov_nz;

FILE* cov_file() {
    return interval_dump;
}

std::mutex cov_mutex;
}  // namespace

progressive_rerank::progressive_rerank(const stage_context& c,
                                       const shortlist& best,
                                       const residual_store& high,
                                       const residual_store& low,
                                       progressive_bounds bounds,
                                       size_t k,
                                       size_t m,
                                       progressive_arena& arena)
    : c_(c),
      best_(best),
      high_(bounds.split == 0 ? high : c.residual),
      low_(bounds.split == 0 ? low : c.residual),
      bounds_(bounds),
      k_(k),
      m_(m),
      n_(best.docs.size()),
      arena_(arena),
      exact_(best.docs.size(), -std::numeric_limits<float>::infinity()) {
    if (bounds.split && (bounds.split < 4 || bounds.split > 7 || !c.residual.resident()))
        throw std::invalid_argument(
            "progressive reranking: emulated splits 4..7 need the 8-bit residual in RAM");
    if ((!bounds.split && (high.residual_bits() != 4 || low.residual_bits() != 4)) ||
        c.residual.residual_bits() != 8)
        throw std::invalid_argument(
            "progressive reranking: 4-bit planes of an 8-bit residual tier");
    if (!n_)
        return;
    // The high plane's score S: its 4-bit query objects (low-plane values at their midpoint).
    const size_t dim = c.index.padded_dim;
    for (size_t i = 0; i < c.nq; ++i) {
        float* row = const_cast<float*>(c.q.rotated.data() + i * dim);
        if (bounds.split) {
            // Emulated split: 8-bit query objects and factors. The dropped low bits are uniform
            // on 0..L-1 (L = 2^(8 - split)), zeroed in the record and put at their midpoint
            // (L - 1) / 2 through cbex.
            const double levels = double(1u << (8 - bounds.split)), mid = (levels - 1) / 2;
            point_.emplace_back(row, dim, size_t(8));
            double sum = 0;
            for (size_t d = 0; d < dim; ++d)
                sum += row[d];
            point_.back().cbex_sumq -= float(mid * sum);
        } else {
            point_.emplace_back(row, dim, size_t(4));
        }
    }
    // The query's rerank layout (query prep) quantizes the same rows, so the high plane's is a copy
    // with 4-bit centering. With an int8 high-plane query (--progressive-high-query-bits 8, the high
    // plane's kernel amx8) it is built on its own.
    prepared_ = (c.q.rerank() && !bounds.split
                     ? high_.prepare_rerank_from(*c.q.rerank(), point_.data(), c.nq, layout_)
                     : high_.prepare_rerank(point_.data(), c.nq, layout_))
                    ? &layout_
                    : nullptr;
    const bool int8_query = prepared_ && layout_.qbits == 8 && !bounds.split;
    if (bounds.confidence > 0) {
        z_decision_ = normal_quantile(bounds.confidence);
        bounds_.z = z_decision_ / std::sqrt(2.0);  // the intervals of the early reads and the audit
    }
    if (!kernels::residual_has_argmax(high_.kernel()))
        throw std::invalid_argument(
            "progressive reranking's covariance bound needs a rerank kernel with an argmax form: blocked, vnni, amx or "
            "amx8");
    sigma_.resize(n_);
    // V per unit factor^2. With the 4-bit planes, the high plane's factor is 16 f8 and the dropped
    // low-plane values are uniform on 0..15 (variance 21.25), so V = 21.25 / 256 (q_i . q_k). An
    // emulated split keeps the 8-bit factor, with L = 2^(8 - split) dropped levels: (L^2 - 1) / 12.
    // An int8 high-plane query (step s per query token: the token's largest |q| / 127) adds each
    // token's rounding variance on the diagonal. Each pair's rounding error is f4 sum_d e_d c_d,
    // with e_d uniform on +-s/2 and c_d the 4-bit plane's integer code 16 sign + 4-bit code
    // (0..31): variance s^2 dim E[c^2] / 12, with E[c^2] = 31 * 63 / 6 for uniform codes,
    // independent across query tokens. A 16-bit query's step is 256 times smaller, and its rounding
    // is ignored.
    const double levels = bounds.split ? double(1u << (8 - bounds.split)) : 16;
    const double unit = (levels * levels - 1) / 12 / (bounds.split ? 1 : 256);
    // The query's Gram matrix (query_tables::gram, float), shared with the adaptive shortlist.
    cov_lanes_ = (c.nq + 15) / 16 * 16;
    if (c.q.gram_lanes != cov_lanes_ || c.q.gram.size() != c.nq * cov_lanes_)
        throw std::logic_error(
            "progressive reranking: the query's Gram matrix is not prepared (prepare_refine_tables)");
    cov_.resize(c.nq * cov_lanes_);
    for (size_t x = 0; x < cov_.size(); ++x)
        cov_[x] = float(unit * double(c.q.gram[x]));
    if (int8_query)
        for (size_t i = 0; i < c.nq; ++i) {
            const double step = layout_.scale[i], top = 31;
            cov_[i * cov_lanes_ + i] += float(step * step * double(dim) * top * (2 * top + 1) / 72);
        }
    mid_.resize(n_);
    lo_.resize(n_);
    hi_.resize(n_);
    high_records_.assign(n_, nullptr);
    if (cov_file() && bounds.split == 4 && bounds.audit)
        covdump_.assign(n_, {});  // --dump-intervals
    dropped_.assign(n_, 0);
    // Early reads need both planes read from SSD and low-plane reads at all; automatic also needs
    // the flat tier in DRAM (the hybrid placement).
    early_on_ = !bounds.split && bounds.reads != progressive_bounds::low_reads::none &&
                !high_.resident() && !low_.resident() &&
                (bounds.early == progressive_bounds::early_reads::on ||
                 (bounds.early == progressive_bounds::early_reads::automatic && c.flat.resident()));
}

// Document j's --dump-intervals row from its 8-bit record `rec` (split 4: the DRAM record): its
// id, token count and 8-bit score, then cov_per_token values per query token.
void progressive_rerank::covdump_pairs(size_t j, const uint8_t* rec, size_t worker) {
    const auto& index = c_.index;
    const size_t dim = index.padded_dim, nq = c_.nq, count = index.doc_len(best_.docs[j]);
    auto& words = c_.team.local<rerank_signs>(worker).words;
    const uint8_t* signs = signs_of(index, c_.flat, best_, j, words);
    const auto* sw = reinterpret_cast<const uint64_t*>(signs);
    auto& row = covdump_[j];
    row.assign(3 + nq * cov_per_token, 0.f);
    const uint32_t doc = uint32_t(best_.docs[j]);
    std::memcpy(&row[0], &doc, sizeof doc);
    row[1] = float(count);
    row[2] = c_.residual.score_signed(
        best_.docs[j], rec, signs, c_.q.residual.data(), nq, c_.q.rerank());
    std::vector<double> s8(count), e(count);
    std::vector<float> f(count);
    for (size_t t = 0; t < count; ++t)
        std::memcpy(&f[t], rec + count * dim + t * sizeof(float), sizeof(float));
    for (size_t i = 0; i < nq; ++i) {
        const float* q = c_.q.residual[i].rotated_query;
        double norm = 0;
        for (size_t d = 0; d < dim; ++d)
            norm += double(q[d]) * q[d];
        const double width = std::sqrt(21.25 * norm);
        size_t t4 = 0;
        double best4 = -1e300, best8 = -1e300;
        for (size_t t = 0; t < count; ++t) {
            const uint8_t* code = rec + t * dim;
            const uint64_t* sg = sw + t * dim / 64;
            // a: q . the integer codes (256 sign + 8-bit code); b: q . the low-plane values'
            // offsets from 7.5, so s8 - e is the high plane's score.
            double a = 0, b = 0;
            for (size_t d = 0; d < dim; ++d) {
                a += double(q[d]) * (double((sg[d / 64] >> (d % 64)) & 1) * 256 + code[d]);
                b += double(q[d]) * (double(code[d] & 15) - 7.5);
            }
            s8[t] = f[t] * (a - c_.q.residual[i].cbex_sumq), e[t] = f[t] * b;
            if (s8[t] - e[t] > best4)
                best4 = s8[t] - e[t], t4 = t;
            best8 = std::max(best8, s8[t]);
        }
        float* out = row.data() + 3 + i * cov_per_token;
        out[0] = float(t4), out[1] = float(best4), out[2] = f[t4], out[3] = float(s8[t4]),
        out[4] = float(best8);
        for (size_t z = 0; z < cov_nz; ++z) {
            double lo = -1e300, hi = -1e300;
            for (size_t t = 0; t < count; ++t) {
                const double s4 = s8[t] - e[t], w = cov_z[z] * width * f[t];
                lo = std::max(lo, s4 - w), hi = std::max(hi, s4 + w);
            }
            out[5 + z] = float(lo), out[5 + cov_nz + z] = float(hi);
        }
    }
}

// Writes the query's --dump-intervals block: a header {magic, nq, documents, values per token}, the
// tokens' widths and Gram matrix, then every document's row (zeros where none was recorded).
progressive_rerank::~progressive_rerank() {
    if (covdump_.empty())
        return;
    const size_t nq = c_.nq, dim = c_.index.padded_dim;
    std::vector<float> head(nq + nq * nq);
    for (size_t i = 0; i < nq; ++i) {
        const float* a = c_.q.residual[i].rotated_query;
        double norm = 0;
        for (size_t d = 0; d < dim; ++d)
            norm += double(a[d]) * a[d];
        head[i] = float(std::sqrt(21.25 * norm));
        for (size_t k = 0; k < nq; ++k) {
            const float* b = c_.q.residual[k].rotated_query;
            double g = 0;
            for (size_t d = 0; d < dim; ++d)
                g += double(a[d]) * b[d];
            head[nq + i * nq + k] = float(g);
        }
    }
    const uint32_t meta[4] = {0x564f4351u, uint32_t(nq), uint32_t(n_), uint32_t(cov_per_token)};
    std::lock_guard<std::mutex> lock(cov_mutex);
    FILE* out = cov_file();
    std::fwrite(meta, sizeof meta, 1, out);
    std::fwrite(head.data(), sizeof(float), head.size(), out);
    for (const auto& row : covdump_) {
        if (row.empty()) {
            const std::vector<float> none(3 + nq * cov_per_token, 0.f);
            std::fwrite(none.data(), sizeof(float), none.size(), out);
        } else {
            std::fwrite(row.data(), sizeof(float), row.size(), out);
        }
    }
    std::fflush(out);
}

namespace {
// A worker's emulated high-plane record (progressive_bounds::split).
struct split_record {
    std::vector<uint8_t> bytes;
};
}  // namespace

// 1. Document j's interval from its high-plane record `rec` (nullptr for an empty document): the
// high-plane score S and sigma_d.
void progressive_rerank::bound(size_t j, const uint8_t* rec, size_t worker) {
    if (!covdump_.empty() && rec)
        covdump_pairs(j, rec, worker);  // --dump-intervals
    const auto& index = c_.index;
    const size_t dim = index.padded_dim;
    size_t factor_at = index.doc_len(best_.docs[j]) * dim / 2;
    if (bounds_.split && rec) {
        // The emulated high plane: the 8-bit record with its low bits zeroed.
        const size_t count = index.doc_len(best_.docs[j]);
        auto& bytes = c_.team.local<split_record>(worker).bytes;
        bytes.assign(rec, rec + count * (dim + sizeof(float)));
        const uint8_t keep = uint8_t(0xffu << (8 - bounds_.split));
        for (size_t b = 0; b < count * dim; ++b)
            bytes[b] &= keep;
        rec = bytes.data();
        factor_at = count * dim;
    }
    auto& words = c_.team.local<rerank_signs>(worker).words;
    const uint8_t* signs = signs_of(index, c_.flat, best_, j, words);
    // The high-plane score and winners from one pass, then sigma_d from V.
    auto& scratch = c_.team.local<cov_scratch>(worker);
    const size_t count = index.doc_len(best_.docs[j]);
    scratch.winner.resize(c_.nq);
    scratch.factors.resize(count);
    float score;
    if (!high_.score_signed_argmax(best_.docs[j],
                                   rec,
                                   signs,
                                   point_.data(),
                                   c_.nq,
                                   prepared_,
                                   scratch.winner.data(),
                                   score))
        throw std::invalid_argument(
            "progressive reranking's covariance bound needs a rerank kernel with an argmax form (blocked, vnni, amx)");
    if (count)
        std::memcpy(scratch.factors.data(), rec + factor_at, count * sizeof(float));
    const float var =
        count ? kernels::residual_cov_variance(
                    scratch.winner.data(), scratch.factors.data(), cov_.data(), c_.nq, cov_lanes_)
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
// memory, so pages a query does not use are never touched. --progressive-audit keeps every
// document's codes.
io::fetch_consumer progressive_rerank::keep_high() {
    const auto& team = c_.team;
    const size_t half = c_.index.padded_dim / 2,
                 kept = half + (low_.scales() ? 0 : sizeof(float));  // per token
    size_t total = 0;
    for (size_t j = 0; j < n_; ++j)
        total += c_.index.doc_len(best_.docs[j]) * kept;
    if (arena_.bytes < total)
        arena_.data.reset(new uint8_t[total]), arena_.bytes = total;
    used_ = 0;
    for (size_t w = 0; w < team.size(); ++w) {
        auto& lows = team.local<running_lows>(w);
        lows.heap.clear(), lows.strict.clear();
    }
    return [this, kept, keep_k = std::min(k_, n_)](size_t j, const uint8_t* rec, size_t worker) {
        bound(j, rec, worker);
        auto& lows = c_.team.local<running_lows>(worker);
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
        if (out && !bounds_.audit)
            dropped_[j] = 1;
        if (!rec || (out && !bounds_.audit))
            return;  // high_records_[j] stays nullptr: out
        // With early reads, a document checked against the estimated thresholds, not read early,
        // and with its upper bound below the estimated k-th lower bound rarely needs its low plane.
        // Its codes are not kept; if the decision needs it, read_low_early reads its high plane
        // again with its low plane. Kept: documents read early, those above that estimate (a later
        // estimate may still read them early), those that arrive before the worker's first
        // estimate (not checked yet), and all once the early arena is spent.
        if (early && !bounds_.audit) {
            const auto& e = c_.team.local<early_state>(worker);
            if (!issued_[j] && !e.full && e.next > e.gate && hi_[j] < e.tau_k)
                return;
        }
        const size_t bytes = c_.index.doc_len(best_.docs[j]) * kept;
        uint8_t* dst = arena_.data.get() + used_.fetch_add(bytes, std::memory_order_relaxed);
        std::memcpy(dst, rec, bytes);
        high_records_[j] = dst;
    };
}

// The high plane in DRAM: every document bounded from its record, which stays in place.
void progressive_rerank::score_high_resident() {
    c_.team.for_each(n_, [&](size_t j, size_t worker) {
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
                                   trace::query_trace* t) {
    if (!n_)
        return;
    if (high_.resident())
        return score_high_resident();
    if (early_on_)
        begin_early();
    io::fetch_timing timing;
    io::fetch_batch(c_.team,
                    high_.direct_file(),
                    high_.extents(best_.docs),
                    io::fetch_slot::residual,
                    high_.fetch(),
                    stream,
                    keep_high(),
                    &timing);
    add(record, timing);
    if (t)
        t->detail("progressive_high_ms", timing.fetch_ms),
            t->detail("progressive_high_blocked_ms", timing.blocked_ms);
}

// Early reads (progressive_bounds::early): each worker's arena and running bounds, set up before
// the high plane is read.
void progressive_rerank::begin_early() {
    const auto& team = c_.team;
    // The low plane's read bytes from the documents' lengths: the grouped planes put each document
    // on the fewest 4 KiB pages (residual_store's open checks it), which its page-aligned read
    // spans exactly, so the budget needs no extents (a location lookup per shortlisted document).
    const size_t per_token = low_.bytes_per_token(), page = 4096;
    size_t total = 0, largest = 0;
    for (size_t j = 0; j < n_; ++j) {
        const size_t bytes = (c_.index.doc_len(best_.docs[j]) * per_token + page - 1) / page * page;
        total += bytes, largest = std::max(largest, bytes);
    }
    const size_t workers = team.size(), share = (n_ + workers - 1) / workers;
    const size_t capacity =
        std::max(size_t(early_capacity * double(total) / double(workers)), early_batch * largest);
    early_.begin(team, low_.direct_file(), io::fetch_slot::residual_alt, low_.fetch(), capacity);
    issued_.assign(n_, 0);
    kk_ = std::min(k_, n_), mm_ = std::min(std::max<size_t>(m_, 1), kk_);
    for (size_t w = 0; w < workers; ++w) {
        auto& e = team.local<early_state>(w);
        e.m_lows.clear(), e.k_highs.clear(), e.arrived.clear(), e.pending.clear();
        e.seen = 0, e.share = share, e.gate = size_t(early_gate * double(share)), e.next = e.gate,
        e.full = false;
    }
}

// One high-plane record consumed on `worker`: its bounds join the worker's largest ones. Once the
// worker has consumed early_gate of its share, the final thresholds are estimated every
// early_every records (an increasing partial top-k: with a fraction f of the shortlist consumed,
// the final r-th largest bound is estimated by the ceil(r f)-th largest consumed so far, as records
// arrive in an order unrelated to their scores), and every consumed document is checked against
// them. Between estimates, each new document is checked.
void progressive_rerank::early_arrival(size_t j, size_t worker, bool out) {
    auto& e = c_.team.local<early_state>(worker);
    e.arriving = j;
    ++e.seen;
    push_bounded(e.m_lows, mm_, lo_[j]);
    push_bounded(e.k_highs, kk_ + 1, hi_[j]);
    if (e.full)
        return;
    if (!out)
        e.arrived.push_back(j);
    if (e.seen < e.next) {
        if (!out && e.next > e.gate)
            early_consider(j, worker);
    } else {
        const double f = double(e.seen) / double(n_);
        const auto& lows = c_.team.local<running_lows>(worker).heap;
        auto rank = [&](size_t r, size_t have) {
            return std::clamp<size_t>(size_t(std::ceil(double(r) * f)), 1, have);
        };
        e.tau_k = lows.empty() ? -std::numeric_limits<float>::infinity()
                               : rth_largest(lows, rank(kk_, lows.size()));
        e.above_k = rth_largest(e.k_highs, rank(kk_ + 1, e.k_highs.size()));
        e.tau_m = rth_largest(e.m_lows, rank(mm_, e.m_lows.size()));
        e.next = e.seen + early_every;
        for (size_t a : e.arrived)
            early_consider(a, worker);
    }
    if (e.pending.size() >= early_batch)
        early_flush(worker);
}

// Whether document j is read early, by the estimated thresholds: it may reach the top m, or
// (low_reads::all) its interval spans the k-th largest lower and (k+1)-th largest upper bound.
void progressive_rerank::early_consider(size_t j, size_t worker) {
    if (issued_[j])
        return;
    auto& e = c_.team.local<early_state>(worker);
    if (j != e.arriving && !high_records_[j])
        return;  // its codes were not kept (keep_high): read after the decision
    const bool read = hi_[j] >= e.tau_m || (bounds_.reads == progressive_bounds::low_reads::all &&
                                            hi_[j] >= e.tau_k && lo_[j] <= e.above_k);
    if (read)
        issued_[j] = 1, e.pending.push_back(j);
}

// Sends the worker's pending early reads. When the arena is spent, they are left to the decision
// and the worker stops reading early.
void progressive_rerank::early_flush(size_t worker) {
    auto& e = c_.team.local<early_state>(worker);
    if (e.pending.empty())
        return;
    if (!early_.add(c_.team, worker, low_.extents(docs_of(e.pending)), e.pending)) {
        for (size_t j : e.pending)
            issued_[j] = 0;
        e.full = true;  // the arena is spent: the rest wait for the decision
    }
    e.pending.clear();
}

bool progressive_rerank::submit_high(io::fetch_slot slot,
                                     io::fetch_job& job,
                                     trace::stage_record& record) {
    if (!n_)
        return false;
    if (high_.resident()) {
        score_high_resident();
        return false;
    }
    const auto start = std::chrono::steady_clock::now();
    job.submit(c_.team, high_.direct_file(), high_.extents(best_.docs), slot, high_.fetch());
    record.submit_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return true;
}

void progressive_rerank::finish_high(io::fetch_job& job, trace::stage_record& record) {
    io::fetch_timing timing;
    job.consume(c_.team, keep_high(), &timing);
    add(record, timing);
}

// 2. Which documents read their low plane. Out: upper bound below the k-th largest lower bound
// (cannot reach the top k). Certain: lower bound above the (k+1)-th largest upper bound (in the
// top k whatever the low bits say). Every document that is neither out nor certain reads its low
// plane (it may cross rank k), and so does every document that may reach the top m (upper bound
// at least the m-th largest lower bound), so ranks 1..m come in exact 8-bit order. A certain
// document outside that band keeps its 4-bit estimate (the high plane's score): it is in the top
// k, ranked among ranks m+1..k by that estimate. m >= k: every document that may reach the top k
// reads its low plane (the 8-bit rerank's list, in its order).
void progressive_rerank::decide(trace::query_trace& t) {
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
    decision_.assign(bounds_.audit ? n_ : 0, 0);  // audit: 0 out, 1 low plane, 2 kept estimate
    size_t kept_estimates = 0;
    if (z_decision_ > 0) {  // the per-decision rule (progressive_bounds::confidence)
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
            const bool read = bounds_.reads == progressive_bounds::low_reads::all
                                  ? !certain || mm == kk || lead
                              : bounds_.reads == progressive_bounds::low_reads::top_m ? lead
                                                                                      : false;
            if (read) {
                need_.push_back(j);
                if (bounds_.audit)
                    decision_[j] = 1;
            } else {
                exact_[j] = mid_[j], ++kept_estimates;
                if (bounds_.audit)
                    decision_[j] = 2;
            }
        }
        t.detail("progressive_low_docs", double(need_.size()));
        t.detail("progressive_kept_estimates", double(kept_estimates));
        t.detail("progressive_dropped_in_doubt", double(dropped_in_doubt));
        t.detail("progressive_codes_kept_mb", double(used_.load(std::memory_order_relaxed)) / 1e6);
        return;
    }
    // The interval rule: each document's interval S -+ z sigma_d against the thresholds.
    for (size_t j = 0; j < n_; ++j) {
        if (hi_[j] < tau_k_)
            continue;  // out: -infinity
        const bool certain = lo_[j] > above_k_;
        const bool read = bounds_.reads == progressive_bounds::low_reads::all
                              ? !certain || mm == kk || hi_[j] >= tau_m_
                          : bounds_.reads == progressive_bounds::low_reads::top_m ? hi_[j] >= tau_m_
                                                                                  : false;
        if (read) {
            need_.push_back(j);
            if (bounds_.audit)
                decision_[j] = 1;
        } else {
            exact_[j] = mid_[j], ++kept_estimates;
            if (bounds_.audit)
                decision_[j] = 2;
        }
    }
    t.detail("progressive_low_docs", double(need_.size()));
    t.detail("progressive_kept_estimates", double(kept_estimates));
}

// 3. The low plane of the documents that need it: their 8-bit records rebuilt and scored as
// rerank_shortlist scores them.
void progressive_rerank::score_into(std::vector<float>& into,
                                    size_t j,
                                    const uint8_t* low_rec,
                                    size_t worker) {
    const auto& index = c_.index;
    const size_t dim = index.padded_dim, count = index.doc_len(best_.docs[j]);
    auto& words = c_.team.local<rerank_signs>(worker).words;
    if (bounds_.split) {  // emulated: low_rec is the 8-bit record in DRAM
        into[j] = c_.residual.score_signed(best_.docs[j],
                                           low_rec,
                                           signs_of(index, c_.flat, best_, j, words),
                                           c_.q.residual.data(),
                                           c_.nq,
                                           c_.q.rerank());
        return;
    }
    auto& bytes = c_.team.local<rerank_rebuilt>(worker).bytes;
    bytes.resize(count * (dim + sizeof(float)));
    if (count)
        residual_plane_record(high_records_[j], low_rec, count, dim, bytes.data(), low_.scales());
    into[j] = c_.residual.score_signed(best_.docs[j],
                                       bytes.data(),
                                       signs_of(index, c_.flat, best_, j, words),
                                       c_.q.residual.data(),
                                       c_.nq,
                                       c_.q.rerank());
}

std::vector<size_t> progressive_rerank::docs_of(const std::vector<size_t>& which) const {
    std::vector<size_t> docs(which.size());
    for (size_t i = 0; i < which.size(); ++i)
        docs[i] = best_.docs[which[i]];
    return docs;
}

void progressive_rerank::score_low_resident() {
    c_.team.for_each(need_.size(), [&](size_t i, size_t worker) {
        score_into(exact_, need_[i], low_.resident_document(best_.docs[need_[i]]), worker);
    });
}

void progressive_rerank::read_low(bool stream,
                                  trace::stage_record& record,
                                  trace::query_trace& t,
                                  io::fetch_slot slot) {
    if (!n_)
        return;
    decide(t);
    if (low_.resident())
        return score_low_resident();
    if (early_.begun())
        return read_low_early(record, t, slot);
    if (need_.empty())
        return;
    io::fetch_timing timing;
    io::fetch_batch(
        c_.team,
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
    t.detail("progressive_low_ms", timing.fetch_ms),
        t.detail("progressive_low_blocked_ms", timing.blocked_ms);
}

// The low plane with early reads: the documents the decision needs that were not sent early are
// read now (submitted before the early reads are consumed, so the two overlap). Early reads the
// decision does not need are dropped.
void progressive_rerank::read_low_early(trace::stage_record& record,
                                        trace::query_trace& t,
                                        io::fetch_slot slot) {
    const auto& team = c_.team;
    const auto start = std::chrono::steady_clock::now();
    for (size_t w = 0; w < team.size(); ++w) {  // batches never sent
        auto& e = team.local<early_state>(w);
        for (size_t j : e.pending)
            issued_[j] = 0;
        e.pending.clear();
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
                        io::fetch_slot::residual_alt2,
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
        const size_t kept = c_.index.padded_dim / 2 + (low_.scales() ? 0 : sizeof(float));
        high_job.consume(
            team,
            [&](size_t i, const uint8_t* rec, size_t) {
                const size_t bytes = c_.index.doc_len(best_.docs[rehigh[i]]) * kept;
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
    t.detail("progressive_early_docs", double(sent));
    t.detail("progressive_early_used", double(need_.size() - late.size()));
    t.detail("progressive_late_docs", double(late.size()));
    t.detail("progressive_late_rehigh", double(rehigh.size()));
    t.detail("progressive_low_ms",  // from the end of the high plane's reads
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                 .count());
    t.detail("progressive_low_blocked_ms", early_timing.blocked_ms + late_timing.blocked_ms);
}

bool progressive_rerank::submit_low(io::fetch_slot slot,
                                    io::fetch_job& job,
                                    trace::stage_record& record,
                                    trace::query_trace& t) {
    if (!n_)
        return false;
    decide(t);
    if (low_.resident()) {
        score_low_resident();
        return false;
    }
    if (need_.empty())
        return false;
    const auto start = std::chrono::steady_clock::now();
    job.submit(c_.team, low_.direct_file(), low_.extents(docs_of(need_)), slot, low_.fetch());
    record.submit_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return true;
}

void progressive_rerank::finish_low(io::fetch_job& job, trace::stage_record& record) {
    io::fetch_timing timing;
    job.consume(
        c_.team,
        [&](size_t i, const uint8_t* rec, size_t worker) {
            score_into(exact_, need_[i], rec, worker);
        },
        &timing);
    add(record, timing);
}

// 4. Audit (--progressive-audit): every other shortlisted document's low plane too, scored the same way
// into exact8 with synchronous reads not counted in the stage's record. The result is unchanged.
std::vector<float> progressive_rerank::scores(bool stream,
                                              trace::query_trace& t,
                                              io::fetch_slot slot) {
    if (bounds_.audit && n_) {
        auto& a = t.progressive;
        a.docs = best_.docs, a.lo = lo_, a.hi = hi_, a.decision = decision_;
        a.tau_k = tau_k_, a.above_k = above_k_, a.tau_m = tau_m_, a.k = kk_, a.m = mm_;
        a.exact8.assign(n_, 0);
        std::vector<size_t> rest;
        for (size_t j = 0; j < n_; ++j)
            if (decision_[j] == 1)
                a.exact8[j] = exact_[j];
            else
                rest.push_back(j);
        auto audit = [&](size_t i, const uint8_t* rec, size_t worker) {
            score_into(a.exact8, rest[i], rec, worker);
        };
        if (low_.resident()) {
            c_.team.for_each(rest.size(), [&](size_t i, size_t worker) {
                audit(i, low_.resident_document(best_.docs[rest[i]]), worker);
            });
        } else if (!rest.empty()) {
            io::fetch_timing audit_timing;
            io::fetch_batch(c_.team,
                            low_.direct_file(),
                            low_.extents(docs_of(rest)),
                            slot,
                            low_.fetch(),
                            stream,
                            audit,
                            &audit_timing);
        }
    }
    return std::move(exact_);
}

std::vector<float> rerank_progressive(const stage_context& c,
                                      const shortlist& best,
                                      const residual_store& high,
                                      const residual_store& low,
                                      progressive_bounds bounds,
                                      size_t k,
                                      size_t m,
                                      bool stream,
                                      trace::stage_record& record,
                                      trace::query_trace& t) {
    thread_local progressive_arena arena;  // per lane thread; reused across queries
    progressive_rerank progressive(c, best, high, low, bounds, k, m, arena);
    progressive.read_high(stream, record, &t);
    progressive.read_low(stream, record, t);
    return progressive.scores(stream, t);
}

void submit_residual(const exec::team& team,
                     const search::residual_store& residual,
                     const std::vector<size_t>& docs,
                     io::fetch_slot slot,
                     io::fetch_job& job,
                     trace::stage_record& record) {
    if (docs.empty())
        return;
    const auto start = std::chrono::steady_clock::now();
    job.submit(team, residual.direct_file(), residual.extents(docs), slot, residual.fetch());
    record.submit_ms +=
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

std::vector<float> finish_residual(const stage_context& c,
                                   const shortlist& best,
                                   io::fetch_job& job,
                                   trace::stage_record& record) {
    const auto& team = c.team;
    const auto& index = c.index;
    const auto& flat = c.flat;
    const auto& residual = c.residual;
    const auto& q = c.q;
    const size_t nq = c.nq;
    const auto& docs = best.docs;
    std::vector<float> exact(docs.size());
    if (docs.empty())
        return exact;
    io::fetch_timing timing;
    job.consume(
        team,
        [&](size_t j, const uint8_t* rec, size_t worker) {
            auto& words = team.local<rerank_signs>(worker).words;
            exact[j] = residual.score_signed(docs[j],
                                             rec,
                                             signs_of(index, flat, best, j, words),
                                             q.residual.data(),
                                             nq,
                                             q.rerank());
        },
        &timing);
    record.fetch_ms += timing.fetch_ms;
    record.blocked_ms += timing.blocked_ms;
    record.reads += timing.reads;
    record.bytes += timing.bytes;
    return exact;
}
}  // namespace mars::search
