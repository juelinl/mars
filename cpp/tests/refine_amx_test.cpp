// 1-bit refinement on AMX (kernels/refine/one_bit_amx.hpp) against the exact estimate
// sum_q max_t sum_d (b_td - 1/2) q_d f_t in double precision, on documents of every length
// around the 16- and 32-token tile edges. The only error is the int16 query quantization, at most
// sum_q max_t f_t * dim * s_q / 2 with s_q = peak_q / 32639. Skips (passes) without AMX-INT8.
#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include "core/print.hpp"
#include "kernels/refine/one_bit_amx.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/one_bit_index.hpp"
#include "tests/test_index.hpp"
using namespace mars;
using namespace mars::kernels;
using namespace fmt::literals;

namespace mars::test {

void check(bool x, const char* what) {
    if (!x)
        throw std::runtime_error(what);
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        if (!residual_amx_available()) {
            mars::print_line("AMX-INT8 unavailable: skipped");
            return 0;
        }
        const std::vector<int> lens{
            1, 15, 16, 17, 31, 32, 33, 47, 48, 64, 65, 100, 127, 128, 129, 200, 3, 5, 77};
        const size_t dim = 128, n = std::accumulate(lens.begin(), lens.end(), size_t(0));
        std::mt19937 rng(20260924);
        std::normal_distribution<float> normal(0.f, 1.f);
        auto index = mars::test::test_one_bit_index(n, dim, 1);
        std::vector<float> data(n * dim);
        for (size_t t = 0; t < n; ++t) {
            float norm = 0;
            for (size_t d = 0; d < dim; ++d) {
                auto& x = data[t * dim + d];
                x = normal(rng);
                norm += x * x;
            }
            for (size_t d = 0; d < dim; ++d)
                data[t * dim + d] /= std::sqrt(norm);
        }
        mars::test::encode_rows(index, data.data());
        index.set_document_lengths(lens);
        size_t cases = 0;
        double worst = 0;
        for (size_t num_query_tokens : {1, 2, 17, 32}) {
            std::vector<float> rotated(num_query_tokens * dim);
            for (auto& x : rotated)
                x = normal(rng);
            std::vector<query_object> queries;
            for (size_t q = 0; q < num_query_tokens; ++q)
                queries.emplace_back(rotated.data() + q * dim, dim, 4);
            residual_int::query_layout layout;
            residual_int::build_layout(queries.data(), num_query_tokens, dim, 0, layout);
            for (size_t doc = 0; doc < lens.size(); ++doc) {
                const size_t start = index.shape.document_offsets[doc],
                             len = index.shape.doc_len(doc);
                std::vector<uint64_t> signs(len * dim / 64);
                std::memcpy(signs.data(), index.codes.data() + start * dim / 8, len * dim / 8);
                const float* f = index.factors.data() + start;
                double exact = 0, bound = 1e-6;
                double max_f = 0;
                for (size_t t = 0; t < len; ++t)
                    max_f = std::max(max_f, double(f[t]));
                for (size_t q = 0; q < num_query_tokens; ++q) {
                    double best = -std::numeric_limits<double>::infinity(), peak = 0;
                    for (size_t d = 0; d < dim; ++d)
                        peak = std::max(peak, std::abs(double(rotated[q * dim + d])));
                    for (size_t t = 0; t < len; ++t) {
                        double s = 0;
                        for (size_t d = 0; d < dim; ++d)
                            s += (double((signs[t * dim / 64 + d / 64] >> (d % 64)) & 1) - 0.5) *
                                 rotated[q * dim + d];
                        best = std::max(best, s * f[t]);
                    }
                    exact += best;
                    bound += max_f * double(dim) * peak / 32639.0 / 2 + 1e-5 * std::abs(best);
                }
                const float a = one_bit_maxsim_amx(layout, signs.data(), f, len);
                const float b =
                    one_bit_maxsim_amx(signs.data(), f, len, dim, queries.data(), num_query_tokens);
                check(a == b, "prepared and cached layouts differ");
                // Every AMX schedule (--amx-schedule) returns the optimized schedule's score bit
                // for bit, with factors and with a constant factor (null factors).
                const float c = one_bit_maxsim_amx(layout, signs.data(), nullptr, len);
                for (auto schedule : {amx_schedule::kDecodeFirst, amx_schedule::kNaive}) {
                    set_amx_schedule(schedule);
                    const float as = one_bit_maxsim_amx(layout, signs.data(), f, len);
                    const float cs = one_bit_maxsim_amx(layout, signs.data(), nullptr, len);
                    set_amx_schedule(amx_schedule::kOptimized);
                    check(!std::memcmp(&as, &a, 4) && !std::memcmp(&cs, &c, 4),
                          "an amx schedule changes the score");
                }
                check(std::abs(double(a) - exact) <= bound,
                      "AMX 1-bit score outside the quantization bound");
                worst = std::max(worst, std::abs(double(a) - exact) / bound);
                ++cases;
            }
        }
        mars::print_line("{documents} documents, worst error / bound {worst:.3f}",
                         "documents"_a = cases,
                         "worst"_a = worst);
    } catch (const std::exception& e) {
        mars::print_stderr("FAIL: {error}", "error"_a = e.what());
        return 1;
    }
}
