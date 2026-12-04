#pragma once
// FastScan with a one-bit query (ivf_settings::scan_query_bits 1): per 32-token block, the number
// of dimensions where a token's sign code matches the query's sign, the sum over codebooks of
// popcount(~(code ^ query) & 0xf). On the packed 4-bit codebooks this XOR and popcount is a
// 16-entry table per codebook with entries 0..4, so it runs as an 8-bit FastScan: one shuffle per
// nibble half, accumulated in bytes (at most dim <= 252), instead of the 16-bit tables' two
// shuffles, two 16-bit adds and two shifts per half (fastscan_avx512.hpp). The output order is
// accumulate_hacc's (token i of the block at accu_res[i]); with integer tables both give the same
// sums.
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "core/rabitq/fastscan.hpp"

namespace mars::kernels {
// The query's 8-bit match tables: dim / 4 codebooks x 16 entries, four codebooks per 64-byte
// register (codebook c in 16-byte lane c % 4), as transfer_lut_hacc lays out the low bytes of the
// 16-bit tables. dim must be a multiple of 16 and at most 252, so byte sums cannot overflow.
inline std::vector<uint8_t> bits1_tables(const float* rotated_query, size_t dim) {
    if (dim > 252 || dim % 16)
        throw std::invalid_argument(
            "1-bit query tables: byte sums need dim <= 252, a multiple of 16");
    std::vector<float> signs(dim), lut(dim * 4);
    for (size_t d = 0; d < dim; ++d)
        signs[d] = rotated_query[d] > 0 ? 1.0f : -1.0f;
    // pack_lut: entry e of codebook c sums the query over the dimensions whose code bit is set, so
    // with +-1 signs it is (set and positive) - (set and negative). Adding the codebook's negative
    // count gives the matches.
    mars::rabitq::fastscan::pack_lut(dim, signs.data(), lut.data());
    std::vector<uint8_t> out(dim * 4);
    for (size_t c = 0; c < dim / 4; ++c) {
        int negatives = 0;
        for (size_t d = 0; d < 4; ++d)
            negatives += signs[c * 4 + d] < 0;
        for (size_t e = 0; e < 16; ++e)
            out[(c / 4) * 64 + (c % 4) * 16 + e] = uint8_t(int(lut[c * 16 + e]) + negatives);
    }
    return out;
}

namespace detail {
// 16 byte sums, the four codebook lanes folded, in accumulate_hacc's token order. a holds 64 byte
// sums: byte j of 128-bit lane l is the token at byte j (kPerm0[j]) summed over the codebooks
// c % 4 == l. Adding the 256-bit halves, then the 128-bit halves, sums the four lanes without
// carry, since a sum is at most dim <= 252. The byte shuffle gathers bytes 0, 2, .., 14
// (tokens 0-7), then 1, 3, .., 15 (tokens 8-15), widened to 16 int32.
inline __m512i fold_bits1(__m512i a) {
    const __m256i half =
        _mm256_add_epi8(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
    const __m128i sum =
        _mm_add_epi8(_mm256_castsi256_si128(half), _mm256_extracti128_si256(half, 1));
    const __m128i order = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    return _mm512_cvtepu8_epi32(_mm_shuffle_epi8(sum, order));
}
}  // namespace detail

// Batch query tokens sharing each code load: accu_res[q * 32 + i] = matches of token i with
// query token q. Per 4 codebooks (64 code bytes, codebook c in 128-bit lane c % 4, as in
// accumulate_hacc_queries), the low nibbles (tokens 0-15) and high nibbles (tokens 16-31) index
// each query's table with shuffle_epi8 (byte j of a lane takes entry nibble[j] of that lane's
// 16-byte table), and the entries add as bytes; fold_bits1 then sums the lanes.
template <size_t Batch>
inline void accumulate_bits1(const uint8_t* __restrict__ codes,
                             const uint8_t* const* __restrict__ tables,
                             int32_t* accu_res,
                             size_t dim) {
    const __m512i low_mask = _mm512_set1_epi8(0xf);
    __m512i lo_sum[Batch], hi_sum[Batch];
    for (size_t q = 0; q < Batch; ++q)
        lo_sum[q] = hi_sum[q] = _mm512_setzero_si512();
    for (size_t m = 0; m < dim / 4; m += 4) {
        const __m512i c = _mm512_loadu_si512(codes);
        const __m512i lo = _mm512_and_si512(c, low_mask);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(c, 4), low_mask);
        for (size_t q = 0; q < Batch; ++q) {
            const __m512i table = _mm512_loadu_si512(tables[q] + m * 16);
            lo_sum[q] = _mm512_add_epi8(lo_sum[q], _mm512_shuffle_epi8(table, lo));
            hi_sum[q] = _mm512_add_epi8(hi_sum[q], _mm512_shuffle_epi8(table, hi));
        }
        codes += 64;
    }
    for (size_t q = 0; q < Batch; ++q) {
        _mm512_storeu_si512(accu_res + q * 32, detail::fold_bits1(lo_sum[q]));
        _mm512_storeu_si512(accu_res + q * 32 + 16, detail::fold_bits1(hi_sum[q]));
    }
}
}  // namespace mars::kernels
