// Residual rerank on AVX-512: the blocked register-tile kernel, the pairwise kernel (RaBitQ
// inner products), RaBitQ-Library v0.7.0's estimate and the covariance bound's variance.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "core/query.hpp"
#include "core/rabitq/space.hpp"
#include "core/rabitq/v070.hpp"
#include "kernels/rerank/residual.hpp"

namespace mars::kernels {
namespace {
void check_document(const residual_document& doc, const query_object* queries, size_t nq) {
    if (doc.bits != 4 && doc.bits != 8)
        throw std::invalid_argument("residual kernels support 4- or 8-bit codes");
    if (!queries || !nq || (doc.count && (!doc.records || !doc.sign_words)) || doc.padded_dim % 64)
        throw std::invalid_argument("invalid residual document");
}

float scale_of(const residual_document& doc, size_t t) {
    float factor;
    std::memcpy(&factor,
                doc.records + doc.count * (doc.padded_dim * doc.bits / 8) + t * sizeof(float),
                sizeof(float));
    // 0 is a zero vector (residual_format::encode_record); negative or nonfinite is corrupt.
    if (!(factor >= 0) || !std::isfinite(factor))
        throw std::runtime_error("invalid disk residual factor");
    return factor;
}

// Query tokens in dimension-major order, lanes = nq rounded up to 16, cached
// per thread and reused while the incoming rows are byte-identical.
struct query_layout {
    size_t nq = 0, dim = 0, lanes = 0;
    std::vector<float> rows, cbex;
    aligned_vector_64<float> transposed, cbex_lanes;
};

const query_layout& layout_for(const query_object* queries, size_t nq, size_t dim) {
    thread_local query_layout c;
    bool same = c.nq == nq && c.dim == dim;
    for (size_t q = 0; same && q < nq; ++q)
        same =
            !std::memcmp(c.rows.data() + q * dim, queries[q].rotated_query, dim * sizeof(float)) &&
            !std::memcmp(&c.cbex[q], &queries[q].cbex_sumq, sizeof(float));
    if (same)
        return c;
    c.nq = nq;
    c.dim = dim;
    c.lanes = (nq + 15) / 16 * 16;
    c.rows.resize(nq * dim);
    c.cbex.resize(nq);
    c.transposed.assign(dim * c.lanes, 0.f);
    c.cbex_lanes.assign(c.lanes, 0.f);
    for (size_t q = 0; q < nq; ++q) {
        std::memcpy(c.rows.data() + q * dim, queries[q].rotated_query, dim * sizeof(float));
        c.cbex[q] = queries[q].cbex_sumq;
        c.cbex_lanes[q] = c.cbex[q];
        for (size_t d = 0; d < dim; ++d)
            c.transposed[d * c.lanes + q] = queries[q].rotated_query[d];
    }
    return c;
}

// Scores tokens [t0, t0 + TB) against G groups of 16 query tokens: one pass over the dimensions,
// accumulators in registers, running per-query maxima in best. A (argmax): also each query
// lane's winning token in token[] (the first on ties; `first` is t0).
//   1. per dimension d: load each group's 16 query values (row d of `transposed`, one query
//      token per lane), broadcast token t's decoded code c_td to all lanes, and fmadd:
//      acc[g][t] lane q += q_dq c_td;
//   2. per group, score = (acc - cbex_q) factor_t per lane, checked for NaN and inf (fpclass
//      0x99, as nonfinite_lanes) and folded into the per-lane maxima best (and, with A, the
//      winning token indices).
template <int G, int TB, bool A = false>
inline __mmask16 tile(const float* transposed,
                      size_t lanes,
                      const float* codes,
                      size_t dim,
                      const float* cbex,
                      const float* factors,
                      float* best,
                      int32_t* token = nullptr,
                      int32_t first = 0) {
    __m512 acc[G][TB];
    for (int g = 0; g < G; ++g)
        for (int t = 0; t < TB; ++t)
            acc[g][t] = _mm512_setzero_ps();
    for (size_t d = 0; d < dim; ++d) {
        __m512 q[G];
        for (int g = 0; g < G; ++g)
            q[g] = _mm512_load_ps(transposed + d * lanes + 16 * g);
        for (int t = 0; t < TB; ++t) {
            const __m512 c = _mm512_set1_ps(codes[t * dim + d]);
            for (int g = 0; g < G; ++g)
                acc[g][t] = _mm512_fmadd_ps(q[g], c, acc[g][t]);
        }
    }
    __mmask16 bad = 0;
    for (int g = 0; g < G; ++g) {
        const __m512 cb = _mm512_load_ps(cbex + 16 * g);
        __m512 b = _mm512_loadu_ps(best + 16 * g);
        __m512i w, id;
        if constexpr (A)
            w = _mm512_loadu_si512(token + 16 * g), id = _mm512_set1_epi32(first);
        for (int t = 0; t < TB; ++t) {
            const __m512 score =
                _mm512_mul_ps(_mm512_sub_ps(acc[g][t], cb), _mm512_set1_ps(factors[t]));
            bad |= _mm512_fpclass_ps_mask(score, 0x99);
            // The token index stepped per token, as in finish_argmax (residual_int_avx512.hpp).
            if constexpr (A) {
                w = _mm512_mask_mov_epi32(w, _mm512_cmp_ps_mask(score, b, _CMP_GT_OQ), id);
                id = _mm512_add_epi32(id, _mm512_set1_epi32(1));
            }
            b = _mm512_max_ps(b, score);
        }
        _mm512_storeu_ps(best + 16 * g, b);
        if constexpr (A)
            _mm512_storeu_si512(token + 16 * g, w);
    }
    return bad;
}

template <int G, bool A = false>
__mmask16 tokens(const float* transposed,
                 size_t lanes,
                 const float* codes,
                 size_t dim,
                 const float* cbex,
                 const float* factors,
                 size_t count,
                 float* best,
                 int32_t* token = nullptr) {
    // 12 tokens x G query groups: at most 24 accumulators plus loads in 32 registers.
    constexpr int TB = 12;
    __mmask16 bad = 0;
    size_t t = 0;
    for (; t + TB <= count; t += TB)
        bad |= tile<G, TB, A>(
            transposed, lanes, codes + t * dim, dim, cbex, factors + t, best, token, int32_t(t));
    const size_t rest = count - t;
    const float* c = codes + t * dim;
    const float* f = factors + t;
    auto tail = [&]<int N>() {
        bad |= tile<G, N, A>(transposed, lanes, c, dim, cbex, f, best, token, int32_t(t));
    };
    switch (rest) {
        case 0:
            break;
        case 1:
            tail.template operator()<1>();
            break;
        case 2:
            tail.template operator()<2>();
            break;
        case 3:
            tail.template operator()<3>();
            break;
        case 4:
            tail.template operator()<4>();
            break;
        case 5:
            tail.template operator()<5>();
            break;
        case 6:
            tail.template operator()<6>();
            break;
        case 7:
            tail.template operator()<7>();
            break;
        case 8:
            tail.template operator()<8>();
            break;
        case 9:
            tail.template operator()<9>();
            break;
        case 10:
            tail.template operator()<10>();
            break;
        case 11:
            tail.template operator()<11>();
            break;
        default:
            break;  // rest < TB
    }
    return bad;
}

// Token t's 2^bits * sign + code values for dimensions [i, i + 16) as int32 lanes.
// 4-bit (ip16_fxu4): the 8 bytes of the group hold dimensions i .. i + 7 in their low nibbles
// and i + 8 .. i + 15 in their high nibbles; the two masked words, low nibbles first, make 16
// bytes in dimension order, widened to int32 (values 0..15, so the signed widening is exact).
// 8-bit: 16 code bytes widened to int32. Then 2^bits is added in the lanes whose sign bit
// (bits i % 64 .. + 15 of sign word i / 64) is set.
inline __m512i decode16(const residual_document& doc, size_t t, size_t i) {
    const size_t dim = doc.padded_dim;
    const uint8_t* record = doc.records + t * (dim * doc.bits / 8);
    const auto* signs = reinterpret_cast<const uint64_t*>(doc.sign_words + t * dim / 8);
    const __mmask16 sign = __mmask16(signs[i / 64] >> (i % 64));
    __m512i code;
    if (doc.bits == 4) {
        constexpr int64_t low_nibbles = 0x0f0f0f0f0f0f0f0f;
        int64_t compact;
        std::memcpy(&compact, record + i / 2, 8);
        code = _mm512_cvtepi8_epi32(
            _mm_set_epi64x((compact >> 4) & low_nibbles, compact & low_nibbles));
    } else {
        code = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(record + i)));
    }
    return _mm512_mask_add_epi32(code, sign, code, _mm512_set1_epi32(1 << doc.bits));
}
}  // namespace

namespace {
// residual_maxsim_blocked; with A, also each query token's winning document token in `winner`.
template <bool A>
float maxsim_blocked(const residual_document& doc,
                     const query_object* queries,
                     size_t nq,
                     int32_t* winner) {
    check_document(doc, queries, nq);
    if (!doc.count) {
        if constexpr (A)
            std::fill(winner, winner + nq, -1);
        return -std::numeric_limits<float>::infinity() * float(nq);
    }
    const size_t dim = doc.padded_dim;
    const auto& layout = layout_for(queries, nq, dim);
    // Decode each token once, as floats, row-major.
    thread_local aligned_vector_64<float> codes;
    thread_local std::vector<float> factors;
    codes.resize(doc.count * dim);
    factors.resize(doc.count);
    for (size_t t = 0; t < doc.count; ++t) {
        factors[t] = scale_of(doc, t);
        for (size_t i = 0; i < dim; i += 16)
            _mm512_store_ps(codes.data() + t * dim + i, _mm512_cvtepi32_ps(decode16(doc, t, i)));
    }
    alignas(64) float best[64];
    alignas(64) int32_t token[64];
    const size_t groups = layout.lanes / 16;
    float sum = 0;
    for (size_t g0 = 0; g0 < groups; g0 += 2) {
        std::fill(best, best + 32, -std::numeric_limits<float>::infinity());
        if constexpr (A)
            std::fill(token, token + 32, 0);
        const float* transposed = layout.transposed.data() + 16 * g0;
        const float* cbex = layout.cbex_lanes.data() + 16 * g0;
        const __mmask16 bad = groups - g0 >= 2 ? tokens<2, A>(transposed,
                                                              layout.lanes,
                                                              codes.data(),
                                                              dim,
                                                              cbex,
                                                              factors.data(),
                                                              doc.count,
                                                              best,
                                                              token)
                                               : tokens<1, A>(transposed,
                                                              layout.lanes,
                                                              codes.data(),
                                                              dim,
                                                              cbex,
                                                              factors.data(),
                                                              doc.count,
                                                              best,
                                                              token);
        if (bad)
            throw std::runtime_error("nonfinite disk residual score");
        for (size_t q = 16 * g0; q < std::min(nq, 16 * g0 + 32); ++q) {
            sum += best[q - 16 * g0];
            if constexpr (A)
                winner[q] = token[q - 16 * g0];
        }
    }
    return sum;
}
}  // namespace

float residual_maxsim_blocked(const residual_document& doc,
                              const query_object* queries,
                              size_t nq) {
    return maxsim_blocked<false>(doc, queries, nq, nullptr);
}

float residual_maxsim_argmax_blocked(const residual_document& doc,
                                     const query_object* queries,
                                     size_t nq,
                                     int32_t* winner) {
    return maxsim_blocked<true>(doc, queries, nq, winner);
}

// Register form: lane[g] holds the winners of query tokens 16 g .. 16 g + 15. For each query
// token i, the lanes k whose winner equals winner[i] (cmpeq mask) gain f^2 V[i][k] (mask3_fmadd:
// a * b + c in the masked lanes, c elsewhere); the group accumulators are then added and
// reduced to one float.
float residual_cov_variance(
    const int32_t* winner, const float* factors, const float* V, size_t nq, size_t lanes) {
    if (lanes > 64 || lanes % 16 || nq > lanes) {  // beyond the register form: plain loops
        double var = 0;
        for (size_t i = 0; i < nq; ++i)
            for (size_t k = 0; k < nq; ++k)
                if (winner[i] == winner[k] && winner[i] >= 0)
                    var += double(factors[winner[i]]) * factors[winner[i]] * V[i * lanes + k];
        return float(var);
    }
    alignas(64) int32_t w[64];
    std::copy(winner, winner + nq, w);
    std::fill(w + nq, w + lanes, -2);  // padding matches no winner
    const size_t groups = lanes / 16;
    __m512i lane[4];
    __m512 acc[4];
    for (size_t g = 0; g < groups; ++g)
        lane[g] = _mm512_load_si512(w + 16 * g), acc[g] = _mm512_setzero_ps();
    for (size_t i = 0; i < nq; ++i) {
        if (winner[i] < 0)
            continue;  // empty document
        const float f = factors[winner[i]];
        const __m512 f2 = _mm512_set1_ps(f * f);
        const __m512i wi = _mm512_set1_epi32(winner[i]);
        for (size_t g = 0; g < groups; ++g)
            acc[g] = _mm512_mask3_fmadd_ps(_mm512_loadu_ps(V + i * lanes + 16 * g),
                                           f2,
                                           acc[g],
                                           _mm512_cmpeq_epi32_mask(lane[g], wi));
    }
    for (size_t g = 1; g < groups; ++g)
        acc[0] = _mm512_add_ps(acc[0], acc[g]);
    return _mm512_reduce_add_ps(acc[0]);
}

float residual_maxsim_pairwise(const residual_document& doc,
                               const query_object* queries,
                               size_t nq) {
    check_document(doc, queries, nq);
    const size_t dim = doc.padded_dim, code_bytes = dim * doc.bits / 8;
    const auto ip = mars::rabitq::select_excode_ipfunc(doc.bits);
    const float sign_weight = float(1u << doc.bits);
    float sum = 0;
    for (size_t q = 0; q < nq; ++q) {
        float best = -std::numeric_limits<float>::infinity();
        for (size_t t = 0; t < doc.count; ++t) {
            const float factor = scale_of(doc, t);
            const auto* signs = reinterpret_cast<const uint64_t*>(doc.sign_words + t * dim / 8);
            const float sign_ip = mars::rabitq::mask_ip_x0_q(queries[q].rotated_query, signs, dim);
            const float score = (sign_weight * sign_ip +
                                 ip(queries[q].rotated_query, doc.records + t * code_bytes, dim) -
                                 queries[q].cbex_sumq) *
                                factor;
            if (!std::isfinite(score))
                throw std::runtime_error("nonfinite disk residual score");
            best = std::max(best, score);
        }
        sum += best;
    }
    return sum;
}

// RaBitQ-Library v0.7.0's full estimate (split_single_fulldist): per (query token, document
// token) pair, the sign part from mask_ip_x0_q and the 8-bit part from ip16_fxu8_avx512,
// combined as 2^8 * ip_sign + ip_ex + kbxsumq with kbxsumq = -cbex_sumq, times the token's
// factor. The same arithmetic order as the library's release, on MARS's least-significant-bit-
// first signs.
float residual_maxsim_rabitq(const residual_document& doc, const query_object* queries, size_t nq) {
    check_document(doc, queries, nq);
    if (doc.bits != 8)
        throw std::invalid_argument("rerank kernel rabitq scores 8-bit residuals");
    const size_t dim = doc.padded_dim, code_bytes = dim;
    const float sign_weight = float(1u << doc.bits);
    float sum = 0;
    for (size_t q = 0; q < nq; ++q) {
        float best = -std::numeric_limits<float>::infinity();
        for (size_t t = 0; t < doc.count; ++t) {
            const float factor = scale_of(doc, t);
            const auto* signs = reinterpret_cast<const uint64_t*>(doc.sign_words + t * dim / 8);
            const float sign_ip =
                mars::rabitq::v070::mask_ip_x0_q(queries[q].rotated_query, signs, dim);
            const float ex_ip = mars::rabitq::v070::ip16_fxu8_avx512(
                queries[q].rotated_query, doc.records + t * code_bytes, dim);
            const float score = (sign_weight * sign_ip + ex_ip + -queries[q].cbex_sumq) * factor;
            if (!std::isfinite(score))
                throw std::runtime_error("nonfinite disk residual score");
            best = std::max(best, score);
        }
        sum += best;
    }
    return sum;
}
}  // namespace mars::kernels
