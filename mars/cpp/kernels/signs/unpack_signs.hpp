#pragma once
// Inverse of the 32-token FastScan block layout: writes the original sign bytes of tokens
// [first, first + count) of the consecutive blocks starting at `blocks`, where each token has
// `stride` code bytes. The output holds count * stride bytes.
//
// One file per instruction set: unpack_signs_scalar.cpp (the reference) and
// unpack_signs_avx512.cpp (gathers). unpack_packed_signs picks the build's best; another
// instruction set adds unpack_signs_<isa>.cpp and a branch here.
#include <cstddef>
#include <cstdint>

namespace mars::kernels {
void unpack_packed_signs_scalar(
    const uint8_t* blocks, size_t stride, size_t first, size_t count, uint8_t* output);
#if defined(__AVX512F__)
void unpack_packed_signs_avx512(
    const uint8_t* blocks, size_t stride, size_t first, size_t count, uint8_t* output);
#endif
inline void unpack_packed_signs(
    const uint8_t* blocks, size_t stride, size_t first, size_t count, uint8_t* output) {
#if defined(__AVX512F__)
    unpack_packed_signs_avx512(blocks, stride, first, count, output);
#else
    unpack_packed_signs_scalar(blocks, stride, first, count, output);
#endif
}
}  // namespace mars::kernels
