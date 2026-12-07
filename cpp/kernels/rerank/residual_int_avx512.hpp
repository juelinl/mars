#pragma once
// Shared AVX-512 pieces of the integer residual backends (residual_int16_vnni.cpp,
// residual_int8_amx.cpp): one query quantization and one float epilogue, so both
// backends compute the same int32 dot products and the same scores.
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "kernels/rerank/query_layout.hpp"
#include "kernels/rerank/residual.hpp"

namespace mars::kernels::residual_int {
// Per-thread layout, rebuilt only when the query rows change (the check
// compares all query rows: callers scoring many documents per query should
// build one layout with build_layout and pass it to the kernels).
const query_layout& layout_for(const query_object* queries,
                               size_t num_query_tokens,
                               size_t dim,
                               size_t bits,
                               size_t qbits = 16);

// (acc * s_q - cbex_q) * factor for 16 query lanes, folded into best. Lanes are query tokens
// (acc, scale, cbex: one value per lane); factor is the document token's. cvtepi32_ps converts
// the int32 dot products to float, fmsub computes acc * scale - cbex in one rounding, and max_ps
// keeps the larger score per lane. Scales are validated finite and non-negative (load_scales; 0
// for a zero vector) and acc is a bounded integer, so a nonfinite score (overflow) survives into
// best and is caught by one check of the final maxima (nonfinite_lanes).
inline void finish(__m512i acc, __m512 scale, __m512 cbex, float factor, __m512& best) {
    const __m512 score = _mm512_mul_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(acc), scale, cbex),
                                       _mm512_set1_ps(factor));
    best = _mm512_max_ps(best, score);
}

// The bounds kernels (residual_maxsim_bounds_*): per query lane the width delta and the running
// maxima of every pair's score -+ delta * factor. finish_widened is finish() (the same score,
// bit for bit) plus those maxima.
struct widened_lanes {
    __m512 delta, lo, hi;
};

inline void finish_widened(
    __m512i acc, __m512 scale, __m512 cbex, float factor, __m512& best, widened_lanes* w) {
    if (!w)
        return finish(acc, scale, cbex, factor, best);
    const __m512 f = _mm512_set1_ps(factor);
    const __m512 score = _mm512_mul_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(acc), scale, cbex), f);
    const __m512 width = _mm512_mul_ps(w->delta, f);
    best = _mm512_max_ps(best, score);
    w->lo = _mm512_max_ps(w->lo, _mm512_sub_ps(score, width));
    w->hi = _mm512_max_ps(w->hi, _mm512_add_ps(score, width));
}

// The argmax kernels (residual_maxsim_argmax_*): per query lane the index of the document token
// whose score is the running maximum (the first such token on ties). finish_argmax is finish()
// (the same score and maximum, bit for bit) plus one compare and one masked move of `id`, the
// token's index in every lane. Callers step id by one per token with a vector add rather than a
// broadcast from a general register, which would compete with the dot products for a port.
inline void finish_argmax(__m512i acc,
                          __m512 scale,
                          __m512 cbex,
                          float factor,
                          __m512& best,
                          __m512i& token,
                          __m512i id) {
    const __m512 score = _mm512_mul_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(acc), scale, cbex),
                                       _mm512_set1_ps(factor));
    // cmp_ps_mask: one bit per lane where score > best (ordered: false for NaN); mask_mov writes
    // id to those lanes.
    token = _mm512_mask_mov_epi32(token, _mm512_cmp_ps_mask(score, best, _CMP_GT_OQ), id);
    best = _mm512_max_ps(best, score);
}

// Calls f.template operator()<n>() for 0 < n < TB: a register tile's width is a template
// argument, so the last, partial tile of a document dispatches on its width here.
template <int TB, class F>
inline void partial_tile(size_t n, F&& f) {
    [&]<int... N>(std::integer_sequence<int, N...>) {
        ((n == size_t(N + 1) ? (f.template operator()<N + 1>(), 0) : 0), ...);
    }
    (std::make_integer_sequence<int, TB - 1>{});
}

// One bit per NaN or infinite lane: fpclass categories 0x01 quiet NaN, 0x08 +inf, 0x10 -inf,
// 0x80 signaling NaN.
inline __mmask16 nonfinite_lanes(__m512 best) {
    return _mm512_fpclass_ps_mask(best, 0x99);
}

// The layout to score `doc` with: `prepared` (checked against the query
// shape, code bits and query bits) or the per-thread one.
const query_layout& layout_or(const query_layout* prepared,
                              const query_object* queries,
                              size_t num_query_tokens,
                              size_t dim,
                              size_t bits,
                              size_t qbits);
// Validates the document and the queries; throws std::invalid_argument.
void check_document(const residual_document& doc,
                    const query_object* queries,
                    size_t num_query_tokens);
// Copies the document's scales to out[0..count) and rejects any that is not
// finite and non-negative (0: a zero vector).
void load_scales(const residual_document& doc, float* out);
}  // namespace mars::kernels::residual_int
