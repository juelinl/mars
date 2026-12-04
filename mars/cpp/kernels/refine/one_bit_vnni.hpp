#pragma once
// One-bit refinement on AVX-512 VNNI (one_bit_vnni.cpp, compiled with -mavx512vnni -mavx512bw;
// call only after kernels::residual_vnni_available()): the AMX kernel's MaxSim (one_bit_amx.hpp)
// without AMX, bit for bit. Per query token q and document token t, the integer sum_d b_td q_qd
// is exact, with b_td the token's sign bits as 0/1 and q the query quantized per token as
// residual_int::build_layout does with bits 0 (int8 or int16). The float epilogue is the AMX
// kernels' (residual_int::finish): (sum * s_q - cb1_q) * f_t, maxima over t, summed over q in
// order.
//
// vpdpbusd multiplies unsigned by signed bytes. The document's bits are the unsigned operand as
// 0/1 bytes (from sign codes: one masked byte move per token and 64 dimensions; from FastScan
// blocks: dword permutes, AVX-512 F and BW only, no VBMI, so Cascade Lake runs it), broadcast 4
// dimensions at a time against 16 query tokens' bytes of those 4 dimensions (the layout's AMX B
// tiles, [group][dim / 4][16 x 4]).
// Query tokens are lanes; document tokens form a register tile of 12 (int8) or 6 (int16: high
// and low query bytes, two products per 4 dimensions, sum = 256 high + low) times two query
// groups, so no lane computes padding tokens.
#include <cstddef>
#include <cstdint>
#include "kernels/rerank/query_layout.hpp"

namespace mars::kernels {
// MaxSim of one document from token-major sign codes (dim / 8 bytes per token, bit j of byte i =
// dimension 8i + j; flat records of block 8), tokens [0, count). layout: built once per query
// with residual_int::build_layout(queries, nq, dim, 0, layout, 8 or 16). factors: one per token,
// or null for a constant factor (sign-only records), which takes the maxima on the integer sums
// and converts them once per query token, as the AMX kernels do. Returns -infinity * nq for an
// empty document; throws on a nonfinite score.
float one_bit_maxsim_vnni(const residual_int::query_layout& layout,
                          const uint8_t* codes,
                          const float* factors,
                          size_t count);
// The same MaxSim, bit for bit, from 32-token FastScan blocks (flat records of block 32:
// ceil(count / 32) blocks of 32 * dim / 8 bytes), decoded per block with two dword permutes per
// 16 tokens and 4 dimensions.
float one_bit_maxsim_vnni_blocks(const residual_int::query_layout& layout,
                                 const uint8_t* blocks,
                                 const float* factors,
                                 size_t count);
// Each query token's winning document token on the int8 query (layout built with query bits 8)
// into winner[0, nq): the first token t with the largest integer sum sum_d b_td q_qd, the
// one-bit MaxSim's argmax with a constant factor. Token-major sign codes as in
// one_bit_maxsim_vnni; -1 for an empty document. The same register tiles (12 tokens x 2 query
// groups), with the maxima folded with a token index per lane. Feeds search::adaptive_cut's
// variance V.
void one_bit_argmax_vnni(const residual_int::query_layout& layout,
                         const uint8_t* codes,
                         size_t count,
                         int32_t* winner);
}  // namespace mars::kernels
