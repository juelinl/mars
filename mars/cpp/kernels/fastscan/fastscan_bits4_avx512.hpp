#pragma once
// FastScan with a 4-bit query (ivf_settings::scan_query_bits 4), RaBitQ's default query precision
// (8-bit table entries, 16-bit accumulation, as core/rabitq/fastscan.hpp's accumulate), on the
// one-bit codes. The quantizer is symmetric and signed, so sign-only codes need no per-token
// term: per query token, delta = max |q_i| / 7 and q_s[i] = clamp(round(q_i / delta), -7, 7).
// With s_i = +1 where the code bit is set and -1 elsewhere, codebook c's entry e is
// 28 + sum_{k<4} s_{4c+k} q_s[4c+k] in [0, 56], so the accumulated sum minus 7 * dim (28 per
// codebook) is sum_i s_i q_s[i]. RaBitQ's unsigned [v_l, v_r] quantizer would need each token's
// popcount, which sign-only tiers do not store.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "core/rabitq/fastscan.hpp"

namespace mars::kernels {
// One query token's 4-bit tables: dim / 4 codebooks x 16 byte entries in the plain layout
// (codebook c at c * 16, so four codebooks per 64-byte register, codebook c in 16-byte lane
// c % 4, as bits1_tables). score_scale converts an accumulated sum to the 16-bit path's units:
// (sum - 7 * dim) * score_scale estimates sum_{bit set} q_i - sum_i q_i / 2 = sum_i s_i q_i / 2,
// the 16-bit scan's ip - cb1_sumq, so score_scale = delta / 2. bound = score_scale * sum |q_s| is
// the largest score any code reaches, with every sign agreeing with the query's.
// top > 0 quantizes with delta = top / 7 instead of the token's own max |q_i| / 7, so all tokens
// of a query share one step and their sums one unit (make_bits4_query_tables).
struct bits4_tables {
    std::vector<uint8_t> table;
    float score_scale = 0;
    float bound = 0;
};

// Throws unless dim is a multiple of 16 with 14 * dim <= 65535, so every 16-bit sum fits.
inline bits4_tables make_bits4_tables(const float* rotated_query, size_t dim, float top = 0) {
    if (!dim || dim % 16 || dim * 14 > 65535)
        throw std::invalid_argument(
            "4-bit query tables: 16-bit sums need dim <= 4680, a multiple of 16");
    if (!(top > 0))
        for (size_t d = 0; d < dim; ++d)
            top = std::max(top, std::fabs(rotated_query[d]));
    bits4_tables out;
    out.table.assign(dim * 4, 28);
    if (!(top > 0))
        return out;  // a zero query row (padding): every score is 0, never kept
    const float delta = top / 7.0f;
    std::vector<float> levels(dim), lut(dim * 4);
    int magnitude = 0;
    for (size_t d = 0; d < dim; ++d) {
        levels[d] = std::clamp(std::nearbyint(rotated_query[d] / delta), -7.0f, 7.0f);
        magnitude += int(std::fabs(levels[d]));
    }
    // pack_lut: entry e of codebook c sums the levels over the dimensions whose code bit is set
    // (the 16-bit path's bit order), so 2 * entry - (the codebook's level sum) is
    // sum_k s_k q_s[4c + k].
    mars::rabitq::fastscan::pack_lut(dim, levels.data(), lut.data());
    for (size_t c = 0; c < dim / 4; ++c) {
        const float total =
            levels[c * 4] + levels[c * 4 + 1] + levels[c * 4 + 2] + levels[c * 4 + 3];
        for (size_t e = 0; e < 16; ++e)
            out.table[c * 16 + e] = uint8_t(int(28.0f + 2.0f * lut[c * 16 + e] - total));
    }
    out.score_scale = delta / 2;
    out.bound = out.score_scale * float(magnitude);
    return out;
}

// Every query token's 4-bit tables with one quantization step, delta = (the largest |q_i| over
// all tokens) / 7, and score_scale 1. The scan's kept scores are then the exact integers
// sum_i s_i q_s[i] (|.| <= 7 * dim) in one unit for the whole query, so they are stored exactly
// (bins16 at scale 1) and every reduction sums them exactly: identical candidates across
// reductions and an integer top-k selection. unit_scale returns delta / 2, the 16-bit path's
// unit.
inline std::vector<bits4_tables> make_bits4_query_tables(const float* const* rows,
                                                         size_t tokens,
                                                         size_t dim,
                                                         float* unit_scale = nullptr) {
    float top = 0;
    for (size_t t = 0; t < tokens; ++t)
        for (size_t d = 0; d < dim; ++d)
            top = std::max(top, std::fabs(rows[t][d]));
    std::vector<bits4_tables> out;
    out.reserve(tokens);
    for (size_t t = 0; t < tokens; ++t) {
        out.push_back(make_bits4_tables(rows[t], dim, top));
        if (out.back().score_scale > 0) {
            out.back().bound /= out.back().score_scale;
            out.back().score_scale = 1;
        }
    }
    if (unit_scale)
        *unit_scale = top / 14.0f;
    return out;
}

namespace detail {
// The 8 16-bit sums of a register's words with the four codebook lanes folded: the 256-bit
// halves added, then the 128-bit halves.
inline __m128i fold_bits4(__m512i a) {
    const __m256i half =
        _mm256_add_epi16(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
    return _mm_add_epi16(_mm256_castsi256_si128(half), _mm256_extracti128_si256(half, 1));
}
}  // namespace detail

// Batch query tokens sharing each code load: accu_res[q * 32 + i] = token i's sum with query
// token q's tables, in accumulate_hacc's token order. Per nibble half, the 16-bit words hold two
// tokens' bytes (low byte: token w of the lane's 16, high byte: token w + 8, in pack_codes'
// kPerm0 order). The high bytes accumulate shifted down, the low bytes as whole words with the
// high bytes' carry removed at the end (exact mod 2^16; sums are at most 14 * dim).
// Per 4 codebooks (64 code bytes, codebook c in 128-bit lane c % 4): split the nibbles (low:
// tokens 0-15, high: 16-31), look up each query's entries (shuffle_epi8: byte j of a lane takes
// entry nibble[j] of that lane's 16-byte table) and add them into `even` (whole words: token w +
// 256 x token w + 8) and `odd` (the high bytes alone: token w + 8). At the end, per half,
// even - (odd << 8) is tokens 0-7 per lane and odd is tokens 8-15; each is folded over the
// lanes, and the two 8-word results are joined (tokens 0-7, 8-15) and widened to 16 int32.
template <size_t Batch>
inline void accumulate_bits4(const uint8_t* __restrict__ codes,
                             const uint8_t* const* __restrict__ tables,
                             int32_t* accu_res,
                             size_t dim) {
    const __m512i low_mask = _mm512_set1_epi8(0xf);
    __m512i lo_even[Batch], lo_odd[Batch], hi_even[Batch], hi_odd[Batch];
    for (size_t q = 0; q < Batch; ++q)
        lo_even[q] = lo_odd[q] = hi_even[q] = hi_odd[q] = _mm512_setzero_si512();
    for (size_t m = 0; m < dim / 4; m += 4) {
        const __m512i c = _mm512_loadu_si512(codes);
        const __m512i lo = _mm512_and_si512(c, low_mask);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(c, 4), low_mask);
        for (size_t q = 0; q < Batch; ++q) {
            const __m512i table = _mm512_loadu_si512(tables[q] + m * 16);
            const __m512i res_lo = _mm512_shuffle_epi8(table, lo),
                          res_hi = _mm512_shuffle_epi8(table, hi);
            lo_even[q] = _mm512_add_epi16(lo_even[q], res_lo);
            lo_odd[q] = _mm512_add_epi16(lo_odd[q], _mm512_srli_epi16(res_lo, 8));
            hi_even[q] = _mm512_add_epi16(hi_even[q], res_hi);
            hi_odd[q] = _mm512_add_epi16(hi_odd[q], _mm512_srli_epi16(res_hi, 8));
        }
        codes += 64;
    }
    for (size_t q = 0; q < Batch; ++q) {
        const __m512i le = _mm512_sub_epi16(lo_even[q], _mm512_slli_epi16(lo_odd[q], 8));
        const __m512i he = _mm512_sub_epi16(hi_even[q], _mm512_slli_epi16(hi_odd[q], 8));
        _mm512_storeu_si512(
            accu_res + q * 32,
            _mm512_cvtepu16_epi32(_mm256_inserti128_si256(
                _mm256_castsi128_si256(detail::fold_bits4(le)), detail::fold_bits4(lo_odd[q]), 1)));
        _mm512_storeu_si512(
            accu_res + q * 32 + 16,
            _mm512_cvtepu16_epi32(_mm256_inserti128_si256(
                _mm256_castsi128_si256(detail::fold_bits4(he)), detail::fold_bits4(hi_odd[q]), 1)));
    }
}
}  // namespace mars::kernels
