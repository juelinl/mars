#include <immintrin.h>
#include <stdexcept>
#include "kernels/signs/unpack_signs.hpp"

namespace mars::kernels {
// unpack_packed_signs_scalar, 16 output bytes at a time. In a 32-token block, code byte b of
// every token occupies the 32 bytes at block + b * 32: its low nibble (codebook 2b) in bytes
// [0, 16) and its high nibble (codebook 2b + 1) in bytes [16, 32). The token's nibble sits in
// byte `column` of each half: the low nibble of that byte for block lanes 0-15, the high nibble
// for lanes 16-31 (`shift`). For one token and code bytes b..b + 15:
//   1. gather: lane i loads, from each half, the 32-bit word holding byte `column` of code byte
//      b + i (offsets i * 32, scale 1, address rounded down to 4 bytes);
//   2. shift right by the byte's position in the word plus `shift`, keep 4 bits: the two
//      nibbles of byte b + i;
//   3. lo | hi << 4 is the byte; cvtepi32_epi8 keeps each lane's low byte, packing the 16 lanes
//      into 16 contiguous output bytes.
void unpack_packed_signs_avx512(
    const uint8_t* blocks, size_t stride, size_t first, size_t count, uint8_t* output) {
    // Byte offsets of code bytes b..b + 15 from code byte b: 32 bytes apart.
    const auto offsets = _mm512_setr_epi32(
        0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 480);
    for (size_t t = 0; t < count; ++t) {
        const size_t token = first + t, lane = token % 32;
        const size_t column = 2 * (lane % 8) + (lane % 16) / 8;
        const unsigned shift = lane >= 16 ? 4 : 0;
        const auto* block = blocks + (token / 32) * stride * 32;
        size_t b = 0;
        // Gathering 4-byte-aligned words keeps the last column's load inside the packed block.
        for (; b + 16 <= stride; b += 16) {
            const auto* base = block + b * 32 + (column & ~size_t(3));
            const auto shifts = _mm512_set1_epi32((column % 4) * 8 + shift);
            // Codebook 2b (dimensions 8b..8b+3) is the low nibble of byte b.
            const auto lo = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_i32gather_epi32(offsets, base, 1), shifts),
                _mm512_set1_epi32(15));
            const auto hi = _mm512_and_si512(
                _mm512_srlv_epi32(_mm512_i32gather_epi32(offsets, base + 16, 1), shifts),
                _mm512_set1_epi32(15));
            const auto x = _mm512_or_si512(lo, _mm512_slli_epi32(hi, 4));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(output + t * stride + b),
                             _mm512_cvtepi32_epi8(x));
        }
        for (; b < stride; ++b) {  // the last stride % 16 bytes
            output[t * stride + b] = ((block[b * 32 + column] >> shift) & 15) |
                                     (((block[b * 32 + column + 16] >> shift) & 15) << 4);
        }
    }
}
}  // namespace mars::kernels
