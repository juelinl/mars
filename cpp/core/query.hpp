#pragma once

#include <cstddef>
#include <numeric>

namespace mars {

// One rotated query token for the RaBitQ estimators. rotated_query is not owned. cb1_sumq and
// cbex_sumq are the estimators' constant terms c_b * sum(q), with c_b = (2^b - 1) / 2, for the
// one-bit code (b = 1) and the full (1 + ex_bits)-bit code.
struct query_object {
    float* rotated_query;
    float cb1_sumq;
    float cbex_sumq;

    query_object() = default;

    explicit query_object(float* rotated_query, size_t padded_dim, size_t ex_bits);
};

}  // namespace mars
