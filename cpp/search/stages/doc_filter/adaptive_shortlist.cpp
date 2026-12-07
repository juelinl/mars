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
#include "kernels/refine/one_bit_avx512bw.hpp"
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
    if (dim % 64)
        throw std::invalid_argument(
            "adaptive shortlist: padded dimension must be a multiple of 64");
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
    vnni_ = kernels::residual_vnni_available();
    // The refinement's own int8 query rows when it has them (AMX on token-major records, VNNI,
    // AVX-512 BW); otherwise build them.
    const auto& refine = context.tables.refine;
    if (refine.bits == 8 && (refine.vnni || refine.avx512bw || refine.has_rows) &&
        refine.rows.num_query_tokens == num_query_tokens) {
        rows_ = &refine.rows;
    } else {
        kernels::residual_int::build_layout(
            context.tables.objects.data(), num_query_tokens, dim, 0, layout_, 8);
        rows_ = &layout_;
    }
}

// Each query token's winner is the document token with the largest q . (2b - 1), which is the
// token with the largest sum of q over its set bits, since the sum of q is the same for every
// token. Ties go to the first token. The sums are the int8 query's integer sums (the
// refinement's own query precision), on VNNI or AVX-512 BW with the same winners. V adds, for
// each query token i, the Gram row's entries at the query tokens that share i's winner.
double adaptive_cut::variance(const uint8_t* signs, size_t count) const {
    const size_t num_query_tokens = context_.num_query_tokens;
    alignas(64) int32_t win[256];
    std::vector<int32_t> spill;
    int32_t* out = lanes_ <= 256 ? win : (spill.resize(lanes_), spill.data());
    if (vnni_)
        kernels::one_bit_argmax_vnni(*rows_, signs, count, out);
    else
        kernels::one_bit_argmax_avx512bw(*rows_, signs, count, out);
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
