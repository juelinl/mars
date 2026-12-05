#pragma once
#include <memory>
#include <stdexcept>
#include <vector>
#include "core/query.hpp"
#include "core/rabitq/lut.hpp"

namespace mars::kernels {
// RaBitQ lookup tables for each token of one query, built once per query or scan; routing and
// scoring workers share them read-only. validate throws if the context belongs to other queries.
class query_lut_context {
public:
    query_lut_context(const query_object* queries, size_t count, size_t dim)
        : queries_(queries), count_(count), dim_(dim) {
        for (size_t q = 0; q < count; ++q)
            tables_.emplace_back(
                std::make_unique<mars::rabitq::Lut<float>>(queries[q].rotated_query, dim, true));
    }

    void validate(const query_object* queries, size_t count, size_t dim) const {
        if (queries != queries_ || count != count_ || dim != dim_)
            throw std::invalid_argument("prepared LUT context belongs to a different query");
    }

    const auto& tables() const { return tables_; }

private:
    const query_object* queries_;
    size_t count_, dim_;
    std::vector<std::unique_ptr<mars::rabitq::Lut<float>>> tables_;
};
}  // namespace mars::kernels
