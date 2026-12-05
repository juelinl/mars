#pragma once
// The integer rerank kernels' query layout (residual_int::build_layout), in a
// header without intrinsics so query preparation can hold one per query.
#include <cstddef>
#include <cstdint>
#include <vector>
#include "core/aligned_allocator.hpp"

namespace mars {
struct query_object;
}

namespace mars::kernels::residual_int {
// Query token q is quantized once to int16 with its own scale s_q: q16_d = round(q_d / s_q),
// |q16_d| <= qmax <= 32639, so AMX's high byte fits int8. qmax also keeps every dot product with
// codes c <= 2^(bits+1) - 1 inside int32, with room for AMX's high and low byte partials:
// (2^(bits+1) - 1) * dim * (qmax + 128) < 2^31.
// qbits = 8 (AMX only): q8_d = round(q_d / s_q), |q8_d| <= 127, held in `high`; `low` and
// `pairs` stay empty. This changes the scores.
struct query_layout {
    size_t num_query_tokens = 0, dim = 0, bits = 0, lanes = 0,
           query_bits = 16;         // lanes: tokens rounded up to 16
    std::vector<float> rows, cbex;  // the query rows and terms it was built from (cache key)
    aligned_vector_64<float> scale, cbex_lanes;  // per lane; padding lanes 0
    aligned_vector_64<float> cb1_lanes;          // one-bit centering term (refinement), per lane
    // VNNI: [dim / 2][lanes] int32 lanes holding (q16_d, q16_d+1).
    aligned_vector_64<int32_t> pairs;
    // AMX B tiles, q16 = 256 * high + low with low in [-128, 127]:
    // [group][dim / 64][16 rows][64 bytes], byte 4 q + i of row r is
    // dimension 64 k + 4 r + i of query token 16 group + q.
    aligned_vector_64<int8_t> high, low;
};

// Builds `out` for num_query_tokens query tokens of `dim` dimensions against `bits`-bit
// residual codes (0: the 1-bit refinement), query bits 16 or 8.
void build_layout(const query_object* queries,
                  size_t num_query_tokens,
                  size_t dim,
                  size_t bits,
                  query_layout& out,
                  size_t qbits = 16);
// build_layout(queries, from.num_query_tokens, from.dim, bits, out, from.qbits), reusing a layout `from` of the
// same query rows built for other code bits. When both bit counts quantize the query alike (the
// same qmax, as at dim 128 with 4 and 8 bits), the quantized query is copied and only the
// centering terms change (the queries' cbex, whose ex_bits must be `bits`); otherwise it is
// built. The result equals build_layout's either way.
void rebit_layout(const query_layout& from,
                  const query_object* queries,
                  size_t bits,
                  query_layout& out);
}  // namespace mars::kernels::residual_int
