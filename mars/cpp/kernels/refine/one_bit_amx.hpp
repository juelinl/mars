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
// fastscan_amx: the serving kernel, straight from FastScan-packed codes (IVF buckets and flat
//   records: 32-token blocks, dim / 8 code bytes per token). Document tokens are the unsigned
//   tdpbsud operand: one tile row is one 4-dimension codebook of 16 tokens (its bits as 0/1
//   bytes), built from the packed nibbles with two permutes. Query tokens are the signed
//   operand: int16 split into high and low bytes (two products per 64 dimensions), or int8
//   (bits 8: one product, different scores).
// one_bit_maxsim_amx: the same int16 estimate from unpacked sign words through the rerank's
//   4-bit tile kernels (rerank/residual_int8_amx_tiles.hpp); the test oracle that fastscan_amx
//   equals bit for bit.
#include <cstddef>
#include <cstdint>
#include "core/aligned_allocator.hpp"
#include "core/query.hpp"
#include "kernels/rerank/residual_int_avx512.hpp"

namespace mars::kernels::fastscan_amx {
// The query tokens as A tiles: [group of 16][dim / 64][16 rows = tokens][64
// bytes = dimensions], high and low bytes of q16 (bits 16) or the int8 query
// in `high` (bits 8); padding rows are zero.
struct queries {
    size_t nq = 0, dim = 0, groups = 0, bits = 16;
    aligned_vector_64<int8_t> high, low;
    aligned_vector_64<float> scale, cb1;  // per token, padded to 16 * groups
};

// Builds the A tiles of nq query tokens with `bits` 16 or 8.
void prepare(const query_object* tokens, size_t nq, size_t dim, queries& out, size_t bits = 16);
// The tiles of query tokens ids[0 .. n) of `all` (e.g. the tokens that
// visit one IVF bucket), in that order.
void select(const queries& all, const size_t* ids, size_t n, queries& out);
// Scores tokens [0, count) of consecutive FastScan blocks against every query
// token: scores[q * stride + t]. factors: one per token.
void score(const queries& q,
           const uint8_t* blocks,
           size_t count,
           const float* factors,
           float* scores,
           size_t stride);
// MaxSim of one document: the sum over query tokens, in order, of the maximum over its tokens;
// -infinity * nq for an empty document. factors null means a constant factor (sign-only
// records): the maximum is taken on the integer sums and converted once per query token, equal
// bit for bit to all factors 1 since the score increases with the sum. The same holds for the
// kernels below.
float maxsim(const queries& q, const uint8_t* blocks, size_t count, const float* factors);
// The same MaxSim, bit for bit, from token-major sign codes: dim / 8 bytes per token, bit j of
// byte i = dimension 8i + j (flat records of block 8); reads only tokens [0, count).
float maxsim_signs(const queries& q, const uint8_t* codes, size_t count, const float* factors);
}  // namespace mars::kernels::fastscan_amx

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
                         size_t nq);
// With a layout prepared once per query (residual_int::build_layout(queries,
// nq, dim, 0, layout)) and shared read-only by all threads.
float one_bit_maxsim_amx(const residual_int::query_layout& layout,
                         const uint64_t* sign_words,
                         const float* factors,
                         size_t count);
}  // namespace mars::kernels
