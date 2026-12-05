// The int16 inner product behind mean_nndescent_options::int16 (mean_nndescent.hpp), on AVX-512
// VNNI. Only this file is compiled with VNNI, so call mean_dot_vnni only after
// mean_dot_vnni_available().
#include <immintrin.h>
#include <cstddef>
#include <cstdint>

namespace mars::construction {
bool mean_dot_vnni_available() {
    return __builtin_cpu_supports("avx512vnni");
}

int32_t mean_dot_vnni(const int16_t* a, const int16_t* b, size_t dim) {  // dim: a multiple of 32
    // vpdpwssd: each of the 16 int32 lanes adds a[2l] b[2l] + a[2l + 1] b[2l + 1], so one step
    // covers 32 dimensions. The lanes are summed at the end.
    __m512i acc = _mm512_setzero_si512();
    for (size_t j = 0; j < dim; j += 32)
        acc = _mm512_dpwssd_epi32(acc, _mm512_loadu_si512(a + j), _mm512_loadu_si512(b + j));
    return _mm512_reduce_add_epi32(acc);
}
}  // namespace mars::construction
