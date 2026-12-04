#pragma once
// FastScan table accumulation, AVX-512: per 32-token block, the 16-bit (high-accuracy) table
// sums over the packed 4-bit codebooks, for one query token (accumulate_hacc) or Batch of them
// sharing each code load (accumulate_hacc_queries). Shared by routing, the IVF bucket scan and
// the AVX-512 one-bit refinement. The table layout is core/rabitq/highacc_fastscan.hpp. Scalar
// reference: refine/one_bit_scalar.hpp, whose lut16 decodes a table and sums the same entries
// from unpacked sign codes.
#include <immintrin.h>
#include <cstddef>
#include <cstdint>

namespace mars::kernels {
// One query token: the block's 32 table sums into accu_res, by the steps of
// accumulate_hacc_queries below.
inline void accumulate_hacc(const uint8_t* __restrict__ codes,
                            const uint8_t* __restrict__ hc_lut,
                            int32_t* accu_res,
                            size_t dim) {
    __m512i low_mask = _mm512_set1_epi8(0xf);
    __m512i accu[2][4];

    for (auto& a : accu) {
        for (auto& reg : a) {
            reg = _mm512_setzero_si512();
        }
    }

    size_t num_codebook = dim >> 2;

    for (size_t m = 0; m < num_codebook; m += 4) {
        __m512i c = _mm512_loadu_si512(codes);
        __m512i lo = _mm512_and_si512(c, low_mask);
        __m512i hi = _mm512_and_si512(_mm512_srli_epi16(c, 4), low_mask);

        // Steps 2 and 3: accu[0] adds the tables' low bytes, accu[1] their high bytes.
        for (auto& i : accu) {
            __m512i lut = _mm512_loadu_si512(hc_lut);

            __m512i res_lo = _mm512_shuffle_epi8(lut, lo);
            __m512i res_hi = _mm512_shuffle_epi8(lut, hi);

            i[0] = _mm512_add_epi16(i[0], res_lo);
            i[1] = _mm512_add_epi16(i[1], _mm512_srli_epi16(res_lo, 8));

            i[2] = _mm512_add_epi16(i[2], res_hi);
            i[3] = _mm512_add_epi16(i[3], _mm512_srli_epi16(res_hi, 8));

            hc_lut += 64;
        }
        codes += 64;
    }

    __m512i res[2];
    __m512i dis0[2];
    __m512i dis1[2];

    for (size_t i = 0; i < 2; ++i) {
        __m256i tmp0 = _mm256_add_epi16(_mm512_castsi512_si256(accu[i][0]),
                                        _mm512_extracti64x4_epi64(accu[i][0], 1));
        __m256i tmp1 = _mm256_add_epi16(_mm512_castsi512_si256(accu[i][1]),
                                        _mm512_extracti64x4_epi64(accu[i][1], 1));
        tmp0 = _mm256_sub_epi16(tmp0, _mm256_slli_epi16(tmp1, 8));

        dis0[i] =
            _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm256_permute2f128_si256(tmp0, tmp1, 0x21)),
                             _mm512_cvtepu16_epi32(_mm256_blend_epi32(tmp0, tmp1, 0xF0)));

        __m256i tmp2 = _mm256_add_epi16(_mm512_castsi512_si256(accu[i][2]),
                                        _mm512_extracti64x4_epi64(accu[i][2], 1));
        __m256i tmp3 = _mm256_add_epi16(_mm512_castsi512_si256(accu[i][3]),
                                        _mm512_extracti64x4_epi64(accu[i][3], 1));
        tmp2 = _mm256_sub_epi16(tmp2, _mm256_slli_epi16(tmp3, 8));

        dis1[i] =
            _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm256_permute2f128_si256(tmp2, tmp3, 0x21)),
                             _mm512_cvtepu16_epi32(_mm256_blend_epi32(tmp2, tmp3, 0xF0)));
    }
    // Step 6: low-byte sums + (high-byte sums << 8).
    res[0] = _mm512_add_epi32(dis0[0], _mm512_slli_epi32(dis0[1], 8));  // tokens 0-15
    res[1] = _mm512_add_epi32(dis1[0], _mm512_slli_epi32(dis1[1], 8));  // tokens 16-31

    _mm512_storeu_epi32(accu_res, res[0]);
    _mm512_storeu_epi32(accu_res + 16, res[1]);
}

// accumulate_hacc for Batch query tokens: each packed-code load and nibble extraction is shared
// by the Batch query tables.
// Layouts, per 4 codebooks (16 dimensions); a 512-bit register is four 128-bit lanes, codebook c
// in lane c % 4:
//   codes: 64 bytes; byte j of a lane holds token kPerm0[j] (j / 2 for even j, j / 2 + 8 for odd
//     j) in its low nibble and that token + 16 in its high nibble (rabitq::fastscan::pack_codes);
//   tables[q]: 128 bytes, the low bytes of each codebook's 16 16-bit entries (64 bytes), then the
//     high bytes (transfer_lut_hacc).
// Per 4 codebooks:
//   1. split the code bytes into low nibbles (tokens 0-15) and high nibbles (tokens 16-31);
//   2. per query and table half (low bytes, high bytes): shuffle_epi8(lut, idx) sets byte j of
//      each lane to byte idx[j] of the same lane of lut, which is each token's entry in that
//      lane's codebook table;
//   3. add the entries as 16-bit words: word w of a lane is token w's entry (low byte) + 256 x
//      token w + 8's (high byte); i[0] (low nibbles) and i[2] (high nibbles) add whole words,
//      i[1] and i[3] the high bytes alone.
// Then per query and table half:
//   4. fold the four lanes to two (add the 256-bit halves); word - (i[1] << 8) leaves token w's
//      sum (mod 2^16), and i[1] holds token w + 8's;
//   5. permute2f128 (tmp0's upper lane, tmp1's lower) + blend (tmp0's lower lane, tmp1's upper),
//      widened to int32 and added: the two lanes summed, tokens 0-7 then 8-15 (dis0; dis1 the
//      same for tokens 16-31);
//   6. the 16-bit entries' sum = low-half sum + (high-half sum << 8), tokens 0-31 at
//      accu_res[q * 32 ..].
template <size_t Batch>
inline void accumulate_hacc_queries(const uint8_t* __restrict__ codes,
                                    const uint8_t* const* __restrict__ tables,
                                    int32_t* accu_res,
                                    size_t dim) {
    __m512i low_mask = _mm512_set1_epi8(0xf);
    __m512i accumulators[Batch][2][4];

    for (auto& accu : accumulators)
        for (auto& a : accu) {
            for (auto& reg : a) {
                reg = _mm512_setzero_si512();
            }
        }

    size_t num_codebook = dim >> 2;

    for (size_t m = 0; m < num_codebook; m += 4) {
        // 1. The 16-bit shift moves each byte's high nibble down; the mask drops the neighbour's.
        __m512i c = _mm512_loadu_si512(codes);
        __m512i lo = _mm512_and_si512(c, low_mask);
        __m512i hi = _mm512_and_si512(_mm512_srli_epi16(c, 4), low_mask);

        for (size_t q = 0; q < Batch; ++q) {
            const uint8_t* hc_lut = tables[q] + (m / 4) * 128;
            for (auto& i : accumulators[q]) {
                __m512i lut = _mm512_loadu_si512(hc_lut);

                // 2. and 3.
                __m512i res_lo = _mm512_shuffle_epi8(lut, lo);
                __m512i res_hi = _mm512_shuffle_epi8(lut, hi);

                i[0] = _mm512_add_epi16(i[0], res_lo);
                i[1] = _mm512_add_epi16(i[1], _mm512_srli_epi16(res_lo, 8));

                i[2] = _mm512_add_epi16(i[2], res_hi);
                i[3] = _mm512_add_epi16(i[3], _mm512_srli_epi16(res_hi, 8));

                hc_lut += 64;
            }
        }
        codes += 64;
    }

    for (size_t q = 0; q < Batch; ++q) {
        auto& accu = accumulators[q];
        __m512i res[2];
        __m512i dis0[2];
        __m512i dis1[2];

        for (size_t i = 0; i < 2; ++i) {  // i: the low-byte (0) or high-byte (1) table half
            // 4. and 5., tokens 0-15 (low nibbles)
            __m256i tmp0 = _mm256_add_epi16(_mm512_castsi512_si256(accu[i][0]),
                                            _mm512_extracti64x4_epi64(accu[i][0], 1));
            __m256i tmp1 = _mm256_add_epi16(_mm512_castsi512_si256(accu[i][1]),
                                            _mm512_extracti64x4_epi64(accu[i][1], 1));
            tmp0 = _mm256_sub_epi16(tmp0, _mm256_slli_epi16(tmp1, 8));

            dis0[i] =
                _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm256_permute2f128_si256(tmp0, tmp1, 0x21)),
                                 _mm512_cvtepu16_epi32(_mm256_blend_epi32(tmp0, tmp1, 0xF0)));

            // tokens 16-31 (high nibbles)
            __m256i tmp2 = _mm256_add_epi16(_mm512_castsi512_si256(accu[i][2]),
                                            _mm512_extracti64x4_epi64(accu[i][2], 1));
            __m256i tmp3 = _mm256_add_epi16(_mm512_castsi512_si256(accu[i][3]),
                                            _mm512_extracti64x4_epi64(accu[i][3], 1));
            tmp2 = _mm256_sub_epi16(tmp2, _mm256_slli_epi16(tmp3, 8));

            dis1[i] =
                _mm512_add_epi32(_mm512_cvtepu16_epi32(_mm256_permute2f128_si256(tmp2, tmp3, 0x21)),
                                 _mm512_cvtepu16_epi32(_mm256_blend_epi32(tmp2, tmp3, 0xF0)));
        }
        // 6. Low-byte sums + (high-byte sums << 8).
        res[0] = _mm512_add_epi32(dis0[0], _mm512_slli_epi32(dis0[1], 8));  // tokens 0-15
        res[1] = _mm512_add_epi32(dis1[0], _mm512_slli_epi32(dis1[1], 8));  // tokens 16-31

        _mm512_storeu_epi32(accu_res + q * 32, res[0]);
        _mm512_storeu_epi32(accu_res + q * 32 + 16, res[1]);
    }
}
}  // namespace mars::kernels
