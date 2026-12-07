// See one_bit_vnni.hpp. Compiled with -mavx512vnni -mavx512bw; the kernels are one_bit_integer.hpp's
// with the products on vpdpbusd.
#include "kernels/refine/one_bit_vnni.hpp"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include "kernels/refine/one_bit_integer.hpp"

namespace mars::kernels {
namespace {
void check(const query_layout& L, const uint8_t* codes) {
    check_refine_input(L, codes, true);
    if (!residual_vnni_available())
        throw std::runtime_error("AVX-512 VNNI is not available");
}
}  // namespace

float one_bit_maxsim_vnni(const query_layout& L,
                          const uint8_t* codes,
                          const float* factors,
                          size_t count) {
    if (!count)
        return -std::numeric_limits<float>::infinity() * float(L.num_query_tokens);
    check(L, codes);
    return one_bit_maxsim<true>(L, codes, factors, count);
}

void one_bit_argmax_vnni(const query_layout& L,
                         const uint8_t* codes,
                         size_t count,
                         int32_t* winner) {
    if (!count)
        return std::fill(winner, winner + L.num_query_tokens, -1);
    check(L, codes);
    one_bit_argmax<true>(L, codes, count, winner);
}
}  // namespace mars::kernels
