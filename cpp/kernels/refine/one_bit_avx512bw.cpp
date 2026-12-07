// See one_bit_avx512bw.hpp: one_bit_integer.hpp's kernels with the products on vpmaddubsw.
#include "kernels/refine/one_bit_avx512bw.hpp"
#include <algorithm>
#include <limits>
#include "kernels/refine/one_bit_integer.hpp"

namespace mars::kernels {
float one_bit_maxsim_avx512bw(const query_layout& L,
                              const uint8_t* codes,
                              const float* factors,
                              size_t count) {
    if (!count)
        return -std::numeric_limits<float>::infinity() * float(L.num_query_tokens);
    check_refine_input(L, codes, false);
    return one_bit_maxsim<false>(L, codes, factors, count);
}

void one_bit_argmax_avx512bw(const query_layout& L,
                             const uint8_t* codes,
                             size_t count,
                             int32_t* winner) {
    if (!count)
        return std::fill(winner, winner + L.num_query_tokens, -1);
    check_refine_input(L, codes, false);
    one_bit_argmax<false>(L, codes, count, winner);
}
}  // namespace mars::kernels
