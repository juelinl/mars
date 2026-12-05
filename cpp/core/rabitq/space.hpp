// Derived from RaBitQ-Library (https://github.com/VectorDB-NTU/RaBitQ-Library, commit 3f23aef; Apache License 2.0,
// see LICENSE in this directory). Modified by the MARS authors: NOTICE.md lists the changes.

#pragma once

#include <emmintrin.h>
#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <type_traits>

#include "core/rabitq/defines.hpp"
#include "core/rabitq/tools.hpp"

namespace mars::rabitq {
namespace scalar_impl {
// Defined for uint8_t and uint16_t only (AVX-512; the tail rounds with std::round).
template <typename T>
void scalar_quantize_optimized(T* __restrict__ result, const float* __restrict__ vec0, size_t dim, float lo,
                               float delta);

template <>
inline void scalar_quantize_optimized<uint8_t>(uint8_t* __restrict__ result, const float* __restrict__ vec0, size_t dim,
                                               float lo, float delta) {
    size_t mul16 = dim - (dim & 0b1111);
    size_t i = 0;
    float one_over_delta = 1 / delta;
    auto lo512 = _mm512_set1_ps(lo);
    auto od512 = _mm512_set1_ps(one_over_delta);
    for (; i < mul16; i += 16) {
        auto cur = _mm512_loadu_ps(&vec0[i]);
        cur = _mm512_mul_ps(_mm512_sub_ps(cur, lo512), od512);
        auto i8 = _mm512_cvtepi32_epi8(_mm512_cvtps_epi32(cur));
        _mm_storeu_epi8(&result[i], i8);
    }
    for (; i < dim; ++i) { result[i] = static_cast<uint8_t>(std::round((vec0[i] - lo) * one_over_delta)); }
}

template <>
inline void scalar_quantize_optimized<uint16_t>(uint16_t* __restrict__ result, const float* __restrict__ vec0,
                                                size_t dim, float lo, float delta) {
    size_t mul16 = dim - (dim & 0b1111);
    size_t i = 0;
    float one_over_delta = 1 / delta;
    auto lo512 = _mm512_set1_ps(lo);
    auto ow512 = _mm512_set1_ps(one_over_delta);
    for (; i < mul16; i += 16) {
        auto cur = _mm512_loadu_ps(&vec0[i]);
        cur = _mm512_mul_ps(_mm512_sub_ps(cur, lo512), ow512);
        auto i16 = _mm512_cvtepi32_epi16(_mm512_cvtps_epi32(cur));
        _mm256_storeu_epi16(&result[i], i16);
    }
    for (; i < dim; ++i) { result[i] = static_cast<uint16_t>(std::round((vec0[i] - lo) * one_over_delta)); }
}
}  // namespace scalar_impl

// data[i] *= val. Element-wise, so any loop gives the bits Eigen's did.
template <typename T>
inline void vec_rescale(T* data, size_t dim, T val) {
    for (size_t i = 0; i < dim; ++i) data[i] *= val;
}

// The smallest and largest coordinate (order-independent: min and max are exact).
template <typename T>
inline void data_range(const T* __restrict__ vec0, size_t dim, T& lo, T& hi) {
    lo = hi = vec0[0];
    for (size_t i = 1; i < dim; ++i) {
        lo = std::min(lo, vec0[i]);
        hi = std::max(hi, vec0[i]);
    }
}

// pack 0/1 data to unsigned integer (LSB-first: dimension i+j maps to bit j)
template <typename T>
inline void pack_binary(const int* __restrict__ binary_code, T* __restrict__ compact_code, size_t length) {
    constexpr size_t kTypeBits = sizeof(T) * 8;

    for (size_t i = 0; i < length; i += kTypeBits) {
        T cur = 0;
        for (size_t j = 0; j < kTypeBits; ++j) { cur |= (static_cast<T>(binary_code[i + j]) << j); }
        *compact_code = cur;
        ++compact_code;
    }
}

template <typename T, typename TD>
void scalar_quantize(T* __restrict__ result, const TD* __restrict__ vec0, size_t dim, TD lo, TD delta) {
    assert_integral<T>();
    scalar_impl::scalar_quantize_optimized(result, vec0, dim, lo, delta);
}

}  // namespace mars::rabitq
