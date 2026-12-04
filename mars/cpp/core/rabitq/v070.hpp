#pragma once
// RaBitQ-Library v0.7.0 (tag v0.7.0; Apache License 2.0, see LICENSE and NOTICE.md in this directory):
// the release's default AVX-512 kernels, for the AVX-512 arm of the paper's CPU kernel comparison. The arithmetic
// is the release's, operation for operation; only the bit order differs. MARS stores sign codes least-significant bit
// first (dimension d is bit d % 64 of word d / 64; FastScan tables are indexed with bit i = coordinate i of the
// 4-dimension group), where the library stores them most-significant bit first. Each port therefore keeps the
// release's summation order and moves only which bit selects which value.
//   mask_ip_x0_q:     src/simd/packed_tail_avx2.hpp mask_ip_avx2 (the AVX-512 entry calls the AVX2 kernel).
//   ip16_fxu8_avx512: src/simd/space_excode_avx512.cpp, unchanged (8-bit codes are one byte per dimension).
//   pack_lut:         src/fastscan/fastscan_avx512.cpp pack_lut_avx512.
//   quantize_u8:      src/simd/space_avx512.cpp scalar_quantize_uint8_avx512 with round_away_from_zero.
//   The release's default 8-bit FastScan table (fastscan/detail/lut.hpp Lut<float>, no high accuracy) is
//   mars::rabitq::Lut<float>'s v070 constructor (lut.hpp), built from pack_lut and quantize_u8.
#include "core/rabitq/space.hpp"
#include <immintrin.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
namespace mars::rabitq::v070 {
// Sum of the query coordinates whose sign bit is set (the base-code inner product). The release reads each 64-bit
// word as two 32-bit halves, coordinates 0-31 first, and moves coordinate j of a half into a maskload lane's sign
// bit with a variable left shift. With LSB-first words, coordinate j of a half is bit j, so its shift is 31 - j.
inline float mask_ip_x0_q(const float* query, const uint64_t* data, size_t padded_dim) {
    if (padded_dim % 64) throw std::invalid_argument("v070::mask_ip_x0_q needs a multiple of 64 dimensions");
    const size_t num_blk = padded_dim / 64;
    const float* it_query = query;
    const __m256i shifts0 = _mm256_setr_epi32(31, 30, 29, 28, 27, 26, 25, 24);
    const __m256i shifts1 = _mm256_setr_epi32(23, 22, 21, 20, 19, 18, 17, 16);
    const __m256i shifts2 = _mm256_setr_epi32(15, 14, 13, 12, 11, 10, 9, 8);
    const __m256i shifts3 = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    __m256 sum0 = _mm256_setzero_ps();
    __m256 sum1 = _mm256_setzero_ps();
    __m256 sum2 = _mm256_setzero_ps();
    __m256 sum3 = _mm256_setzero_ps();
    for (size_t i = 0; i < num_blk; ++i) {
        for (size_t half = 0; half < 2; ++half) {
            const int32_t word = int32_t(uint32_t(data[i] >> (32 * half)));
            const __m256i bits = _mm256_set1_epi32(word);
            sum0 = _mm256_add_ps(sum0, _mm256_maskload_ps(it_query, _mm256_sllv_epi32(bits, shifts0)));
            sum1 = _mm256_add_ps(sum1, _mm256_maskload_ps(it_query + 8, _mm256_sllv_epi32(bits, shifts1)));
            sum2 = _mm256_add_ps(sum2, _mm256_maskload_ps(it_query + 16, _mm256_sllv_epi32(bits, shifts2)));
            sum3 = _mm256_add_ps(sum3, _mm256_maskload_ps(it_query + 24, _mm256_sllv_epi32(bits, shifts3)));
            it_query += 32;
        }
    }
    const __m256 sum = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
    __m128 lanes = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    lanes = _mm_add_ps(lanes, _mm_movehl_ps(lanes, lanes));
    return _mm_cvtss_f32(_mm_add_ss(lanes, _mm_movehdup_ps(lanes)));
}
// Inner product of the float query with 8-bit codes (one byte per dimension), unchanged from the release.
inline float ip16_fxu8_avx512(const float* __restrict__ query, const uint8_t* __restrict__ code, size_t dim) {
    __m512 sum0 = _mm512_setzero_ps(), sum1 = sum0, sum2 = sum0, sum3 = sum0;
    const auto unpack_code = [&](size_t k) {
        return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(code + k))));
    };
    size_t i = 0;
    for (; i + 64 <= dim; i += 64) {
        sum0 = _mm512_fmadd_ps(unpack_code(i), _mm512_loadu_ps(query + i), sum0);
        sum1 = _mm512_fmadd_ps(unpack_code(i + 16), _mm512_loadu_ps(query + i + 16), sum1);
        sum2 = _mm512_fmadd_ps(unpack_code(i + 32), _mm512_loadu_ps(query + i + 32), sum2);
        sum3 = _mm512_fmadd_ps(unpack_code(i + 48), _mm512_loadu_ps(query + i + 48), sum3);
    }
    for (; i < dim; i += 16) sum0 = _mm512_fmadd_ps(unpack_code(i), _mm512_loadu_ps(query + i), sum0);
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3)));
}
// FastScan tables: for each group of 4 coordinates, the 16 subset sums, each added in coordinate order starting from
// +0. The release's lanes use bit 3 for coordinate 0 (masks FF00, F0F0, CCCC, AAAA); here bit i is coordinate i.
inline void pack_lut(size_t dim, const float* query, float* lut) {
    volatile float zero = 0;  // keep the initial +0 addition observable for signed-zero inputs, as the release does
    for (size_t group = 0; group < dim / 4; ++group) {
        __m512 values = _mm512_set1_ps(zero);
        values = _mm512_mask_add_ps(values, 0xAAAA, values, _mm512_set1_ps(query[0]));
        values = _mm512_mask_add_ps(values, 0xCCCC, values, _mm512_set1_ps(query[1]));
        values = _mm512_mask_add_ps(values, 0xF0F0, values, _mm512_set1_ps(query[2]));
        values = _mm512_mask_add_ps(values, 0xFF00, values, _mm512_set1_ps(query[3]));
        _mm512_storeu_ps(lut, values);
        query += 4;
        lut += 16;
    }
}
inline __m512 round_away_from_zero(__m512 value) {
    const __m512 truncated = _mm512_roundscale_ps(value, _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    const __m512 sign = _mm512_set1_ps(-0.0F);
    const __m512 fraction = _mm512_andnot_ps(sign, _mm512_sub_ps(value, truncated));
    const __mmask16 round_mask = _mm512_cmp_ps_mask(fraction, _mm512_set1_ps(0.5F), _CMP_GE_OQ);
    const __m512 signed_one = _mm512_or_ps(_mm512_and_ps(value, sign), _mm512_set1_ps(1.0F));
    return _mm512_mask_add_ps(truncated, round_mask, truncated, signed_one);
}
inline void quantize_u8(uint8_t* result, const float* vec0, size_t dim, float lo, float delta) {
    const size_t mul16 = dim - (dim & 0b1111);
    size_t i = 0;
    const float one_over_delta = 1.0F / delta;
    const __m512 lo512 = _mm512_set1_ps(lo), od512 = _mm512_set1_ps(one_over_delta);
    for (; i < mul16; i += 16) {
        __m512 cur = _mm512_loadu_ps(&vec0[i]);
        cur = _mm512_mul_ps(_mm512_sub_ps(cur, lo512), od512);
        const __m128i i8 = _mm512_cvtusepi32_epi8(_mm512_cvttps_epi32(round_away_from_zero(cur)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(&result[i]), i8);
    }
    for (; i < dim; ++i) result[i] = static_cast<uint8_t>(std::round((vec0[i] - lo) * one_over_delta));
}
}  // namespace mars::rabitq::v070
