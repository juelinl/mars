#pragma once
// One-bit refinement on AVX-512 BW (one_bit_avx512bw.cpp): the VNNI kernels (one_bit_vnni.hpp)
// for CPUs without VNNI, such as Skylake-SP. The same int8 query layout, integer sums and float
// epilogue, so the scores and winners equal the VNNI and AMX kernels' bit for bit; each vpdpbusd
// becomes vpmaddubsw plus an int16 add (one_bit_integer.hpp). The int8 query only (query bits 8,
// the refinement's).
#include <cstddef>
#include <cstdint>
#include "kernels/rerank/query_layout.hpp"

namespace mars::kernels {
// one_bit_maxsim_vnni's MaxSim: token-major sign codes, tokens [0, count), factors per token or
// null (a constant factor).
float one_bit_maxsim_avx512bw(const residual_int::query_layout& layout,
                              const uint8_t* codes,
                              const float* factors,
                              size_t count);
// one_bit_argmax_vnni's winners.
void one_bit_argmax_avx512bw(const residual_int::query_layout& layout,
                             const uint8_t* codes,
                             size_t count,
                             int32_t* winner);
}  // namespace mars::kernels
