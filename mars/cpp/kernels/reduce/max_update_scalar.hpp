#pragma once
// Scalar reference of the reduction's accumulation kernels (max_update.hpp). Every other
// implementation must give bit-identical maxima, sums and output order.
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace mars::kernels::reduce {
// ids: documents (int) or offsets already relative to the range (uint16_t, lo 0).
template <class Id>
inline size_t max_update_scalar(
    const Id* ids, const float* scores, size_t n, int lo, float* maxima, int* touched) {
    size_t m = 0;
    for (size_t j = 0; j < n; ++j) {
        const int o = int(ids[j]) - lo;
        float& value = maxima[o];
        if (value == 0)
            touched[m++] = o;
        value = std::max(value, scores[j]);
    }
    return m;
}

// packed: one uint32 per entry, the range offset in the low 16 bits and an integer score in the
// high 16.
inline size_t max_update_packed_scalar(const uint32_t* packed,
                                       size_t n,
                                       float* maxima,
                                       int* touched) {
    size_t m = 0;
    for (size_t j = 0; j < n; ++j) {
        const int o = int(packed[j] & 0xffff);
        float& value = maxima[o];
        if (value == 0)
            touched[m++] = o;
        value = std::max(value, float(packed[j] >> 16));
    }
    return m;
}

// sum_and_clear with each maximum shifted by `add` and a document's first contribution on top
// of `base` (> 0). With negative shifts the sums stay positive, so zero still marks an untouched
// document, and they rank as the shifted sums.
inline size_t sum_and_clear_shifted_scalar(const int* touched,
                                           size_t m,
                                           float* maxima,
                                           float* sums,
                                           int* documents,
                                           float add,
                                           float base) {
    size_t d = 0;
    for (size_t i = 0; i < m; ++i) {
        const int o = touched[i];
        if (sums[o] == 0)
            documents[d++] = o, sums[o] = base;
        sums[o] += maxima[o] + add;
        maxima[o] = 0;
    }
    return d;
}

inline size_t sum_and_clear_scalar(
    const int* touched, size_t m, float* maxima, float* sums, int* documents) {
    size_t d = 0;
    for (size_t i = 0; i < m; ++i) {
        const int o = touched[i];
        if (sums[o] == 0)
            documents[d++] = o;
        sums[o] += maxima[o];
        maxima[o] = 0;
    }
    return d;
}
}  // namespace mars::kernels::reduce
