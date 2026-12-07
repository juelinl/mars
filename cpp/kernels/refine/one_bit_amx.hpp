#pragma once
// One-bit refinement on AMX-INT8 (one_bit_amx.cpp, compiled with -mamx-tile -mamx-int8; call
// only after kernels::residual_amx_available()). MaxSim of one document: the sum over query
// tokens q of the maximum over its tokens t of
//   score(q, t) = (s_q * sum_d b_td q16_qd - cb1_q) * f_t
// with the query quantized per token (scale s_q; int16 as in rerank/residual_int_avx512.hpp, or
// int8), b_td the token's sign bits and f_t its one-bit factor. The FastScan tables
// (one_bit_avx512.hpp) estimate the same float sum_d (b_td - 1/2) q_d f_t with quantized tables,
// so their scores differ slightly.
//
// one_bit_maxsim_amx: the int16 or int8 estimate from token-major sign words (flat records of block
//   8) through the rerank's 4-bit tile kernels (rerank/residual_int8_amx_tiles.hpp): document
//   tokens are the A operand, the query the B operand. The serving kernel of the AMX refinement.
#include <cstddef>
#include <cstdint>
#include "core/query.hpp"
#include "kernels/rerank/residual_int_avx512.hpp"

namespace mars {
struct query_object;
}

namespace mars::kernels {
// The int16 estimate from sign words (dim / 64 words per token), building the query layout.
float one_bit_maxsim_amx(const uint64_t* sign_words,
                         const float* factors,
                         size_t count,
                         size_t dim,
                         const query_object* queries,
                         size_t num_query_tokens);
// With a layout prepared once per query (residual_int::build_layout(queries,
// num_query_tokens, dim, 0, layout)) and shared read-only by all threads.
float one_bit_maxsim_amx(const residual_int::query_layout& layout,
                         const uint64_t* sign_words,
                         const float* factors,
                         size_t count);
}  // namespace mars::kernels
