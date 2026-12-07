#pragma once
// Float sums in a fixed order: the order of Eigen 3.4's vectorized reduction (Redux.h,
// LinearVectorizedTraversal, AVX-512 packets of 16 floats), which the token encoder used before
// MARS dropped Eigen. Keeping it keeps the factors, codes and so the index files of every index
// built before byte-identical. A different order would change a factor's last bit now and then.
//
// The order, for n terms t(0) .. t(n - 1):
//   - n < 16: t(0) + t(1) + ... left to right;
//   - otherwise two packet accumulators: r0 = P(0), r1 = P(16) (if n >= 32), then r0 += P(i),
//     r1 += P(i + 16) for i = 32, 64, ... while a pair of whole packets remains; r0 += r1; r0 +=
//     the last whole packet when an odd one remains; then the horizontal sum of r0 (below), then
//     the remaining n mod 16 terms left to right.
// P(i) is the packet of terms i .. i + 15. The horizontal sum adds r0's two 256-bit halves, then
// the two 128-bit halves of that, then lanes {0,1} + {2,3}, then lane 0 + lane 1 (Eigen's predux
// for AVX512DQ, AVX and SSE). Each term and each packet term is a product or a square, and each
// accumulation an add, written as separate operations, as Eigen's packet functions were; the
// compiler contracts them in the same places.
//
// The tests check these against direct summation within rounding, and the golden and index tests
// check the files built with them byte for byte.
#include <immintrin.h>
#include <cstddef>

namespace mars {
namespace ordered_sum_detail {
// The horizontal sum of a packet, as Eigen's predux<Packet16f> (AVX512DQ).
inline float horizontal_sum(__m512 packet_sum) {
    const __m256 half_sum =
        _mm256_add_ps(_mm512_extractf32x8_ps(packet_sum, 0), _mm512_extractf32x8_ps(packet_sum, 1));
    const __m128 quarter_sum =
        _mm_add_ps(_mm256_castps256_ps128(half_sum), _mm256_extractf128_ps(half_sum, 1));
    const __m128 pair_sum = _mm_add_ps(quarter_sum, _mm_movehl_ps(quarter_sum, quarter_sum));
    return _mm_cvtss_f32(_mm_add_ss(pair_sum, _mm_shuffle_ps(pair_sum, pair_sum, 1)));
}

// Sums the n terms that `packet(i)` (terms i .. i + 15) and `term(i)` (term i) evaluate.
template <class Packet, class Term>
inline float sum(size_t count, Packet packet, Term term) {
    if (count == 0)
        return 0.0F;
    constexpr size_t kPacket = 16;
    const size_t whole = count / kPacket * kPacket, pairs = count / (2 * kPacket) * (2 * kPacket);
    if (whole == 0) {
        float total = term(0);
        for (size_t i = 1; i < count; ++i)
            total = total + term(i);
        return total;
    }
    __m512 r0 = packet(0);
    if (whole > kPacket) {
        __m512 r1 = packet(kPacket);
        for (size_t i = 2 * kPacket; i < pairs; i += 2 * kPacket) {
            r0 = _mm512_add_ps(r0, packet(i));
            r1 = _mm512_add_ps(r1, packet(i + kPacket));
        }
        r0 = _mm512_add_ps(r0, r1);
        if (whole > pairs)
            r0 = _mm512_add_ps(r0, packet(pairs));
    }
    float total = horizontal_sum(r0);
    for (size_t i = whole; i < count; ++i)
        total = total + term(i);
    return total;
}
}  // namespace ordered_sum_detail

// sum of first[i] * second[i], in the order above.
inline float ordered_dot(const float* first, const float* second, size_t count) {
    return ordered_sum_detail::sum(
        count,
        [&](size_t i) {
            return _mm512_mul_ps(_mm512_loadu_ps(first + i), _mm512_loadu_ps(second + i));
        },
        [&](size_t i) { return first[i] * second[i]; });
}

// sum of values[i] * values[i], in the order above.
inline float ordered_squared_norm(const float* values, size_t count) {
    return ordered_sum_detail::sum(
        count,
        [&](size_t i) {
            const __m512 v = _mm512_loadu_ps(values + i);
            return _mm512_mul_ps(v, v);
        },
        [&](size_t i) { return values[i] * values[i]; });
}
}  // namespace mars
