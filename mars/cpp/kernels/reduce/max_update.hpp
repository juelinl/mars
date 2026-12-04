#pragma once
// Accumulation kernels of the partitioned reduction (search/stages/reduce/partitioned.cpp) for one
// document range held in direct-address arrays (maxima, sums; offset = document - range start;
// zero = untouched).
//
//   max_update     one (range, query token) slice of (document, score) entries:
//                  maxima[o] = max(maxima[o], score), appending each offset whose maximum was
//                  still zero to `touched` (first touch, entry order).
//   sum_and_clear  after a token's slices: sums[o] += maxima[o] and maxima[o] = 0 for every
//                  touched offset, appending each offset whose sum was still zero to
//                  `documents` (first contribution).
//   sum_and_clear_shifted
//                  the same with maxima[o] + add, a first contribution starting from `base`
//                  (the missing-token fill's per-token shift, ivf_settings::fill_missing).
//
// Scores are positive, so zero marks an untouched slot. The maximum is order independent and
// sums are added one token at a time, so every implementation gives bit-identical maxima, sums
// and output order. `touched` and `documents` need room for n and m offsets, plus 16.
//
// One file per instruction set: max_update_scalar.hpp (the reference) and max_update_avx512.hpp
// (gather and scatter with AVX512CD conflict detection, used when the build targets AVX512F and
// AVX512CD). Another instruction set adds max_update_<isa>.hpp with max_update_<isa> and
// sum_and_clear_<isa> and a branch below.
#include "kernels/reduce/max_update_scalar.hpp"
#if defined(__AVX512F__) && defined(__AVX512CD__)
#define MARS_REDUCE_AVX512 1
#include "kernels/reduce/max_update_avx512.hpp"
#endif
#include <cstddef>
#include <cstdint>

namespace mars::kernels::reduce {
// ids: documents (int, lo the range start) or range offsets (uint16_t, lo 0).
template <class Id>
inline size_t max_update(
    const Id* ids, const float* scores, size_t n, int lo, float* maxima, int* touched) {
#ifdef MARS_REDUCE_AVX512
    return max_update_avx512(ids, scores, n, lo, maxima, touched);
#else
    return max_update_scalar(ids, scores, n, lo, maxima, touched);
#endif
}

// Packed entries (offset | integer score << 16, from the bins16 regroup): the same maxima and
// order.
inline size_t max_update_packed(const uint32_t* packed, size_t n, float* maxima, int* touched) {
#ifdef MARS_REDUCE_AVX512
    return max_update_packed_avx512(packed, n, maxima, touched);
#else
    return max_update_packed_scalar(packed, n, maxima, touched);
#endif
}

inline size_t sum_and_clear(
    const int* touched, size_t m, float* maxima, float* sums, int* documents) {
#ifdef MARS_REDUCE_AVX512
    return sum_and_clear_avx512(touched, m, maxima, sums, documents);
#else
    return sum_and_clear_scalar(touched, m, maxima, sums, documents);
#endif
}

inline size_t sum_and_clear_shifted(const int* touched,
                                    size_t m,
                                    float* maxima,
                                    float* sums,
                                    int* documents,
                                    float add,
                                    float base) {
#ifdef MARS_REDUCE_AVX512
    return sum_and_clear_shifted_avx512(touched, m, maxima, sums, documents, add, base);
#else
    return sum_and_clear_shifted_scalar(touched, m, maxima, sums, documents, add, base);
#endif
}

// The instruction set the kernels above use: avx512 or scalar.
inline const char* max_update_isa() {
#ifdef MARS_REDUCE_AVX512
    return "avx512";
#else
    return "scalar";
#endif
}
}  // namespace mars::kernels::reduce
