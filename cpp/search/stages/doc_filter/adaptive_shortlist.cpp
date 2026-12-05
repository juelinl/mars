// The adaptive shortlist's cut (see adaptive_shortlist.hpp): each document's V from its one-bit
// winning tokens, and the threshold from the k best.
#include "search/stages/doc_filter/adaptive_shortlist.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include "core/normal.hpp"
#include "exec/team.hpp"
#include "kernels/refine/one_bit_vnni.hpp"
#include "kernels/rerank/residual.hpp"

namespace mars::search {
namespace {
// A worker's buffer for one document's sign words.
struct adaptive_scratch {
    std::vector<uint64_t> words;
};
}  // namespace

adaptive_cut::adaptive_cut(const stage_context& context, const adaptive_rule& rule)
    : context_(context) {
    if (!(rule.confidence == 0 || (rule.confidence > 0.5 && rule.confidence < 1)) ||
        !(rule.gamma > 0))
        throw std::invalid_argument(
            "adaptive shortlist: confidence must be 0 or in (0.5, 1) and gamma positive");
    const size_t dim = context.shape.padded_dim, num_query_tokens = context.num_query_tokens;
    if (dim % 16)
        throw std::invalid_argument(
            "adaptive shortlist: padded dimension must be a multiple of 16");
    lanes_ = (num_query_tokens + 15) / 16 * 16;
    if (context.tables.gram_lanes != lanes_ ||
        context.tables.gram.size() != num_query_tokens * lanes_)
        throw std::logic_error(
            "adaptive shortlist: the query's Gram matrix is not prepared (prepare_refine_tables)");
    gram_ = context.tables.gram.data();
    double norms = 0;
    for (size_t i = 0; i < num_query_tokens; ++i)
        norms += std::sqrt(double(gram_[i * lanes_ + i]));
    // Width 0 when the rule is off: the cut then only computes V, for calibration.
    width_ = rule.confidence > 0 ? normal_quantile(rule.confidence) * rule.gamma : 0;
    loosest_ = width_ * std::sqrt(2.0) * norms;
    vnni_ = dim % 64 == 0 && kernels::residual_vnni_available();
    if (vnni_) {
        // The refinement's own int8 query rows when it has them (VNNI, or AMX on token-major
        // records); otherwise build them.
        const auto& refine = context.tables.refine;
        if (refine.bits == 8 && (refine.vnni || refine.has_rows) &&
            refine.rows.num_query_tokens == num_query_tokens) {
            rows_ = &refine.rows;
        } else {
            kernels::residual_int::build_layout(
                context.tables.objects.data(), num_query_tokens, dim, 0, layout_, 8);
            rows_ = &layout_;
        }
        return;
    }
    // The float path's query: [group of 16 query tokens][dimension][16 lanes], so dimension d of a
    // group is one vector.
    transposed_.assign(lanes_ * dim, 0.f);
    for (size_t i = 0; i < num_query_tokens; ++i)
        for (size_t d = 0; d < dim; ++d)
            transposed_[(i / 16 * dim + d) * 16 + i % 16] =
                context.tables.residual[i].rotated_query[d];
}

// Each query token's winner is the document token with the largest q . (2b - 1), which is the
// token with the largest sum of q over its set bits, since the sum of q is the same for every
// token. Ties go to the first token. With VNNI the sums are the int8 query's integer sums
// (one_bit_argmax_vnni, the refinement's own query precision); otherwise float sums, 16 query
// tokens per vector. V adds, for each query token i, the Gram row's entries at the query tokens
// that share i's winner.
double adaptive_cut::variance(const uint8_t* signs, size_t count) const {
    const size_t dim = context_.shape.padded_dim, num_query_tokens = context_.num_query_tokens;
    alignas(64) int32_t win[256];
    std::vector<int32_t> spill;
    int32_t* out = lanes_ <= 256 ? win : (spill.resize(lanes_), spill.data());
    if (vnni_) {
        kernels::one_bit_argmax_vnni(*rows_, signs, count, out);
    } else {
        const auto* words = reinterpret_cast<const uint64_t*>(signs);
        for (size_t b = 0; b < lanes_ / 16; ++b) {
            const float* qt = transposed_.data() + b * dim * 16;
            __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
            __m512i token = _mm512_set1_epi32(-1);
            for (size_t t = 0; t < count; ++t) {
                // Per 4 dimensions, accumulator a_i adds dimension d + i's 16 query values where
                // token t's bit is set: the mask -int(bit) is 0xffff (all lanes) or 0 (none).
                // The four accumulators are summed after the loop.
                __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
                size_t bit = t * dim;
                for (size_t d = 0; d < dim; d += 4, bit += 4) {
                    // dim % 4 == 0, so the 4 bits share a word.
                    const uint64_t w = words[bit >> 6] >> (bit & 63);
                    a0 = _mm512_mask_add_ps(
                        a0, __mmask16(-int(w & 1)), a0, _mm512_loadu_ps(qt + d * 16));
                    a1 = _mm512_mask_add_ps(
                        a1, __mmask16(-int(w >> 1 & 1)), a1, _mm512_loadu_ps(qt + d * 16 + 16));
                    a2 = _mm512_mask_add_ps(
                        a2, __mmask16(-int(w >> 2 & 1)), a2, _mm512_loadu_ps(qt + d * 16 + 32));
                    a3 = _mm512_mask_add_ps(
                        a3, __mmask16(-int(w >> 3 & 1)), a3, _mm512_loadu_ps(qt + d * 16 + 48));
                }
                const __m512 sum = _mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3));
                // Lanes where token t is strictly better take its sum and index; ties keep the
                // earlier token.
                const __mmask16 gt = _mm512_cmp_ps_mask(sum, best, _CMP_GT_OQ);
                best = _mm512_mask_mov_ps(best, gt, sum);
                token = _mm512_mask_mov_epi32(token, gt, _mm512_set1_epi32(int32_t(t)));
            }
            _mm512_store_si512(out + b * 16, token);
        }
    }
    for (size_t q = num_query_tokens; q < lanes_; ++q)
        out[q] = -2;  // padding lanes match no winner
    __m512 v = _mm512_setzero_ps();
    for (size_t i = 0; i < num_query_tokens; ++i) {
        if (out[i] < 0)
            continue;
        // `same`: the query tokens j, 16 per step, whose winner is i's; v adds gram[i][j] there.
        const __m512i w = _mm512_set1_epi32(out[i]);
        for (size_t b = 0; b < lanes_; b += 16) {
            const __mmask16 same = _mm512_cmpeq_epi32_mask(_mm512_load_si512(out + b), w);
            v = _mm512_mask_add_ps(v, same, v, _mm512_loadu_ps(gram_ + i * lanes_ + b));
        }
    }
    return _mm512_reduce_add_ps(v);
}

double adaptive_cut::threshold(const std::vector<size_t>& best,
                               float kth,
                               const sign_source& signs) const {
    const size_t k = best.size();
    if (!k)
        return -std::numeric_limits<double>::infinity();
    // The sampled positions (the middle of each of m equal rank blocks), then the k-th; v[m] is
    // the k-th's V.
    const size_t m = std::min(kMeanSamples, k);
    std::vector<size_t> at(m + 1);
    for (size_t j = 0; j < m; ++j)
        at[j] = std::min(k - 1, (2 * j + 1) * k / (2 * m));
    at[m] = k - 1;
    std::vector<double> v(m + 1);
    context_.team.for_each(m + 1, [&](size_t j, size_t worker) {
        auto& scratch = context_.team.local<adaptive_scratch>(worker);
        v[j] = variance(signs(at[j], scratch.words), context_.shape.doc_len(best[at[j]]));
    });
    double mean = 0;
    for (size_t j = 0; j < m; ++j)
        mean += v[j];
    mean /= double(m);
    return double(kth) - width_ * std::sqrt(v[m] + mean);
}
}  // namespace mars::search
