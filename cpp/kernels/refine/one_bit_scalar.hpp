#pragma once
// Scalar reference for 1-bit document scoring (the AVX-512 FastScan kernel is
// kernels/refine/one_bit_avx512.hpp). Plain loops over the document's unpacked sign
// codes and the query tokens' quantized lookup tables; for tests.
//
// Per query token q and document token t, the 1-bit estimate of <q, t> is
//     (delta_q * A(q, t) + sum_vl_q - cb1_sumq) * factor_t,
// where A(q, t) sums the query's 16-bit table entry of each 4-dimension group,
// indexed by that group's four sign bits (bit k = dimension 4g + k, the
// least-significant-bit-first code order). The document score is the sum over
// query tokens, in order, of the maximum over document tokens. The integer sum
// and the maximum are exact and the multiply-add is fused, so the result equals
// the FastScan kernel's bit for bit.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>
#include "core/query.hpp"
#include "core/rabitq/lut.hpp"

namespace mars::kernels::scalar {
// A Lut's table widened to 16 bits, entry [group * 16 + index]. A high-accuracy (16-bit) Lut:
// the inverse of rabitq::fastscan::transfer_lut_hacc (low and high byte planes, four groups of 16
// entries per 128-byte block). An 8-bit Lut stores its entries in that order, one byte each.
inline std::vector<uint16_t> lut16(const rabitq::Lut<float>& lut, size_t padded_dim) {
    const size_t groups = padded_dim / 4;
    std::vector<uint16_t> table(groups * 16);
    const uint8_t* planes = lut.lut();
    if (!lut.hacc()) {
        for (size_t i = 0; i < groups * 16; ++i)
            table[i] = planes[i];
        return table;
    }
    for (size_t g = 0; g < groups; ++g) {
        const uint8_t* lo = planes + (g / 4) * 128 + (g % 4) * 16;
        const uint8_t* hi = lo + 64;
        for (size_t j = 0; j < 16; ++j)
            table[g * 16 + j] = uint16_t(lo[j] | (uint16_t(hi[j]) << 8));
    }
    return table;
}

// codes: count tokens of padded_dim / 8 bytes each (bit j of byte i = dimension 8i + j);
// factors: one per token. An empty document scores -inf.
inline float score_document_1bit(const uint8_t* codes,
                                 const float* factors,
                                 size_t count,
                                 size_t padded_dim,
                                 const std::vector<std::unique_ptr<rabitq::Lut<float>>>& luts,
                                 const query_object* queries,
                                 size_t num_query_tokens) {
    if (!count)
        return -std::numeric_limits<float>::infinity();
    const size_t stride = padded_dim / 8;
    float score = 0;
    for (size_t q = 0; q < num_query_tokens; ++q) {
        const auto table = lut16(*luts[q], padded_dim);
        const float delta = luts[q]->delta(), offset = luts[q]->sum_vl(),
                    bias = queries[q].cb1_sumq;
        float best = -std::numeric_limits<float>::infinity();
        for (size_t t = 0; t < count; ++t) {
            const uint8_t* code = codes + t * stride;
            int32_t accumulated = 0;
            for (size_t byte = 0; byte < stride; ++byte) {
                accumulated += table[(2 * byte) * 16 + (code[byte] & 15)];
                accumulated += table[(2 * byte + 1) * 16 + (code[byte] >> 4)];
            }
            const float ip = std::fma(delta, float(accumulated), offset);
            best = std::max(best, (ip - bias) * factors[t]);
        }
        score += best;
    }
    return score;
}
}  // namespace mars::kernels::scalar
