// Scalar reference for the residual rerank kernels: the MaxSim of
// kernels/rerank/residual.hpp with plain loops, double accumulation and the
// record layout decoded one dimension at a time (4-bit: dimension 16g + j is
// the low nibble of byte 8g + j for j < 8, else the high nibble of byte
// 8g + j - 8; 8-bit: one byte per dimension; sign bit d % 64 of word d / 64).
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include "core/query.hpp"
#include "kernels/rerank/residual.hpp"

namespace mars::kernels {
float residual_maxsim_scalar(const residual_document& doc,
                             const query_object* queries,
                             size_t num_query_tokens) {
    if (doc.bits != 4 && doc.bits != 8)
        throw std::invalid_argument("residual kernels support 4- or 8-bit codes");
    if (!queries || !num_query_tokens || (doc.count && (!doc.records || !doc.sign_words)) ||
        doc.padded_dim % 64)
        throw std::invalid_argument("invalid residual document");
    if (!doc.count)
        return -std::numeric_limits<float>::infinity() * float(num_query_tokens);
    const size_t dim = doc.padded_dim, code_bytes = dim * doc.bits / 8;
    auto value = [&](size_t t, size_t d) {
        const uint8_t* record = doc.records + t * code_bytes;
        unsigned code;
        if (doc.bits == 8)
            code = record[d];
        else {
            const size_t g = d / 16, j = d % 16;
            const uint8_t byte = record[8 * g + j % 8];
            code = j < 8 ? byte & 15u : byte >> 4;
        }
        uint64_t word;
        std::memcpy(&word, doc.sign_words + t * dim / 8 + (d / 64) * 8, 8);
        const unsigned sign = unsigned(word >> (d % 64)) & 1u;
        return double(code + (sign << doc.bits));
    };
    double sum = 0;
    for (size_t q = 0; q < num_query_tokens; ++q) {
        double best = -std::numeric_limits<double>::infinity();
        for (size_t t = 0; t < doc.count; ++t) {
            float factor;
            std::memcpy(
                &factor, doc.records + doc.count * code_bytes + t * sizeof(float), sizeof(float));
            if (!(factor >= 0) || !std::isfinite(factor))
                throw std::runtime_error("invalid disk residual factor");
            double ip = 0;
            for (size_t d = 0; d < dim; ++d)
                ip += double(queries[q].rotated_query[d]) * value(t, d);
            const double score = (ip - double(queries[q].cbex_sumq)) * double(factor);
            if (!std::isfinite(score))
                throw std::runtime_error("nonfinite disk residual score");
            best = std::max(best, score);
        }
        sum += best;
    }
    return float(sum);
}
}  // namespace mars::kernels
