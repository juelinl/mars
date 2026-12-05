// Residual reranking kernels (kernels/rerank/residual.hpp) against the scalar reference
// (residual_maxsim_scalar), on random 4- and 8-bit documents of 0 to 40 tokens and 1 to 40 query
// tokens. Blocked agrees with the scalar reference within float summation error, VNNI within the int16 query
// quantization bound; AMX equals VNNI bit for bit, and its int8 query (amx8) stays within the int8
// bound. Also checked: prepared and converted query layouts, the fused bounds, the argmax forms and
// the covariance bound's variance (residual_cov_variance).
#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
#include "core/print.hpp"
#include "core/query.hpp"
#include "kernels/rerank/query_layout.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/one_bit_index.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "tests/test_index.hpp"
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

void check(bool x, const char* what) {
    if (!x)
        throw std::runtime_error(what);
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    constexpr size_t dim = 128, tokens = 64;
    std::mt19937 rng(23092026);
    std::normal_distribution<float> normal(0.f, 1.f);
    auto index = mars::test::test_one_bit_index(tokens, dim, 1);
    std::vector<float> data(tokens * dim);
    for (size_t t = 0; t < tokens; ++t) {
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
    index.set_document_lengths(std::vector<int>{int(tokens)});
    double worst = 0, worst_int = 0, worst_ref = 0, worst_int8 = 0;
    size_t cases = 0, amx_cases = 0;
    for (size_t bits : {4, 8})
        for (size_t num_query_tokens : {1, 3, 16, 17, 31, 32, 40})
            for (size_t count = 0; count <= 40; ++count) {
                std::vector<float> rotated(num_query_tokens * dim);
                for (auto& x : rotated)
                    x = normal(rng);
                std::vector<query_object> queries;
                for (size_t q = 0; q < num_query_tokens; ++q)
                    queries.emplace_back(rotated.data() + q * dim, dim, bits);
                const size_t code_bytes = dim * bits / 8;
                std::vector<uint8_t> records(count * (code_bytes + 4));
                for (size_t i = 0; i < count * code_bytes; ++i)
                    records[i] = uint8_t(rng());
                for (size_t t = 0; t < count; ++t) {
                    float f = 0.05f + 0.01f * float(rng() % 100);
                    std::memcpy(records.data() + count * code_bytes + t * 4, &f, 4);
                }
                // The magnitude of the summed terms, which scales the float summation error:
                // sum_q ((2^(bits+1) - 1) |q|_1 + |cbex_q|) * max factor.
                auto summed_magnitude = [&] {
                    double scale = 0, max_factor = 0;
                    for (size_t t = 0; t < count; ++t) {
                        float f;
                        std::memcpy(&f, records.data() + count * code_bytes + t * 4, 4);
                        max_factor = std::max(max_factor, double(f));
                    }
                    const double top = double((2u << bits) - 1);  // largest 2^bits * sign + code
                    for (size_t q = 0; q < num_query_tokens; ++q) {
                        double l1 = 0;
                        for (size_t d = 0; d < dim; ++d)
                            l1 += std::abs(double(rotated[q * dim + d]));
                        scale += (top * l1 + std::abs(double(queries[q].cbex_sumq))) * max_factor;
                    }
                    return scale;
                };
                const size_t first = rng() % (tokens - count + 1);
                // The second pass hits the cached query layout.
                for (int repeat = 0; repeat < 2; ++repeat) {
                    const float a = search::score_disk_residual_scalar(index,
                                                                       first,
                                                                       count,
                                                                       records.data(),
                                                                       queries.data(),
                                                                       num_query_tokens,
                                                                       nullptr,
                                                                       bits);
                    const float b = search::score_disk_residual_blocked(index,
                                                                        first,
                                                                        count,
                                                                        records.data(),
                                                                        queries.data(),
                                                                        num_query_tokens,
                                                                        nullptr,
                                                                        bits);
                    if (!count) {
                        check(std::isinf(a) && a == b, "empty document");
                        continue;
                    }
                    // Float summation error scales with the magnitude of the summed terms, not with
                    // the result, whose terms may cancel.
                    const double scale = summed_magnitude();
                    const double rel = std::abs(double(a) - double(b)) / scale;
                    worst = std::max(worst, rel);
                    if (rel >= 1e-6)
                        mars::print_stderr(
                            "nq {nq} count {count} scalar {scalar:.9g} blocked {blocked:.9g} "
                            "scale {scale:.6g}",
                            "nq"_a = num_query_tokens,
                            "count"_a = count,
                            "scalar"_a = a,
                            "blocked"_a = b,
                            "scale"_a = scale);
                    check(rel < 1e-6, "blocked residual score differs");
                    const kernels::residual_document ref{
                        count,
                        dim,
                        bits,
                        records.data(),
                        reinterpret_cast<const uint8_t*>(index.codes.data()) + first * dim / 8};
                    const float exact =
                        kernels::residual_maxsim_scalar(ref, queries.data(), num_query_tokens);
                    for (float v : {a, b}) {
                        const double err = std::abs(double(v) - double(exact)) / scale;
                        worst_ref = std::max(worst_ref, err);
                        check(err < 1e-6, "float residual score differs from the scalar reference");
                    }
                    check(kernels::residual_maxsim(ref,
                                                   queries.data(),
                                                   num_query_tokens,
                                                   kernels::residual_kernel::kScalar) == exact,
                          "scalar dispatch");
                    ++cases;
                    // Integer back ends: the int16 query quantization error is at most
                    // sum_q max_t f_t * (2^(bits+1) - 1) * dim * s_q / 2 with s_q = peak_q / qmax.
                    if (repeat == 0 && kernels::residual_vnni_available()) {
                        const kernels::residual_document doc{
                            count,
                            dim,
                            bits,
                            records.data(),
                            reinterpret_cast<const uint8_t*>(index.codes.data()) + first * dim / 8};
                        const double top = double((2u << bits) - 1);
                        const double qmax =
                            std::min(32639.0, std::floor(2147483647.0 / (top * double(dim))) - 128);
                        double bound = 1e-6 * scale;
                        for (size_t q = 0; q < num_query_tokens; ++q) {
                            double peak = 0, max_factor = 0;
                            for (size_t d = 0; d < dim; ++d)
                                peak = std::max(peak, std::abs(double(rotated[q * dim + d])));
                            for (size_t t = 0; t < count; ++t) {
                                float f;
                                std::memcpy(&f, records.data() + count * code_bytes + t * 4, 4);
                                max_factor = std::max(max_factor, double(f));
                            }
                            bound += max_factor * top * double(dim) * peak / qmax / 2;
                        }
                        const float v =
                            kernels::residual_maxsim_vnni(doc, queries.data(), num_query_tokens);
                        // A layout prepared once gives the same scores as the per-thread lookup.
                        kernels::residual_int::query_layout prepared, prepared8;
                        kernels::residual_int::build_layout(
                            queries.data(), num_query_tokens, dim, bits, prepared, 16);
                        kernels::residual_int::build_layout(
                            queries.data(), num_query_tokens, dim, bits, prepared8, 8);
                        const float vp = kernels::residual_maxsim(doc,
                                                                  queries.data(),
                                                                  num_query_tokens,
                                                                  kernels::residual_kernel::kVnni,
                                                                  &prepared);
                        check(!std::memcmp(&vp, &v, 4), "vnni with a prepared layout differs");
                        // rebit_layout, converting a layout built for the other code width, must
                        // equal build_layout's field by field.
                        {
                            std::vector<query_object> other;
                            for (size_t q = 0; q < num_query_tokens; ++q)
                                other.emplace_back(
                                    const_cast<float*>(queries[q].rotated_query), dim, 12 - bits);
                            for (size_t qb : {size_t(16), size_t(8)}) {
                                kernels::residual_int::query_layout from, rebuilt, direct;
                                kernels::residual_int::build_layout(
                                    other.data(), num_query_tokens, dim, 12 - bits, from, qb);
                                kernels::residual_int::rebit_layout(
                                    from, queries.data(), bits, rebuilt);
                                kernels::residual_int::build_layout(
                                    queries.data(), num_query_tokens, dim, bits, direct, qb);
                                check(rebuilt.bits == direct.bits &&
                                          rebuilt.lanes == direct.lanes &&
                                          rebuilt.rows == direct.rows &&
                                          rebuilt.cbex == direct.cbex &&
                                          rebuilt.scale == direct.scale &&
                                          rebuilt.cbex_lanes == direct.cbex_lanes &&
                                          rebuilt.cb1_lanes == direct.cb1_lanes &&
                                          rebuilt.pairs == direct.pairs &&
                                          rebuilt.high == direct.high && rebuilt.low == direct.low,
                                      "rebit_layout differs from build_layout");
                            }
                        }
                        // Fused bounds: the middle value is the VNNI score bit for bit, and each
                        // end is the MaxSim with every query token's cbex_sumq shifted by delta.
                        {
                            std::vector<float> delta(num_query_tokens);
                            std::vector<query_object> lower(queries.begin(),
                                                            queries.begin() + num_query_tokens),
                                upper = lower;
                            for (size_t q = 0; q < num_query_tokens; ++q) {
                                delta[q] =
                                    0.05f * std::abs(queries[q].cbex_sumq) + 0.25f * float(q % 3);
                                lower[q].cbex_sumq += delta[q], upper[q].cbex_sumq -= delta[q];
                            }
                            float out[3];
                            kernels::residual_maxsim_bounds_vnni(doc,
                                                                 queries.data(),
                                                                 num_query_tokens,
                                                                 delta.data(),
                                                                 &prepared,
                                                                 out);
                            check(!std::memcmp(&out[1], &v, 4),
                                  "fused bounds: score differs from vnni");
                            const float lo =
                                kernels::residual_maxsim_vnni(doc, lower.data(), num_query_tokens);
                            const float hi =
                                kernels::residual_maxsim_vnni(doc, upper.data(), num_query_tokens);
                            const double tol =
                                1e-5 * (std::abs(double(lo)) + std::abs(double(hi)) + scale);
                            check(std::abs(double(out[0]) - lo) <= tol &&
                                      std::abs(double(out[2]) - hi) <= tol,
                                  "fused bounds: ends differ from shifted-cbex scores");
                            check(out[0] <= out[1] && out[1] <= out[2],
                                  "fused bounds: not ordered");
                            // AMX with any schedule: the score equals VNNI's bit for bit, and each
                            // end lies within `tol` of VNNI's, since the epilogues round the
                            // shifted ends in a different order.
                            if (kernels::residual_amx_available()) {
                                for (auto schedule : {kernels::amx_schedule::kOptimized,
                                                      kernels::amx_schedule::kDecodeFirst,
                                                      kernels::amx_schedule::kNaive}) {
                                    kernels::set_amx_schedule(schedule);
                                    float amx[3];
                                    kernels::residual_maxsim_bounds_amx(doc,
                                                                        queries.data(),
                                                                        num_query_tokens,
                                                                        16,
                                                                        delta.data(),
                                                                        &prepared,
                                                                        amx);
                                    check(!std::memcmp(&amx[1], &out[1], sizeof(float)),
                                          "AMX bounds: score differs from VNNI's");
                                    for (int e : {0, 2})
                                        check(
                                            std::abs(double(amx[e]) - out[e]) <= tol,
                                            "AMX bounds: an end differs from VNNI's beyond the tolerance");
                                }
                                kernels::set_amx_schedule(kernels::amx_schedule::kOptimized);
                                float amx8[3];
                                kernels::residual_maxsim_bounds_amx(doc,
                                                                    queries.data(),
                                                                    num_query_tokens,
                                                                    8,
                                                                    delta.data(),
                                                                    &prepared8,
                                                                    amx8);
                                const float m8 = kernels::residual_maxsim_amx(
                                    doc, queries.data(), num_query_tokens, 8, &prepared8);
                                check(!std::memcmp(&amx8[1], &m8, 4) && amx8[0] <= amx8[1] &&
                                          amx8[1] <= amx8[2],
                                      "amx8 bounds: score differs or not ordered");
                            }
                        }
                        // Argmax forms, used by the covariance bound: the score equals the plain
                        // kernel's bit for bit, and each query token's winner is the first document
                        // token whose single-token score is that query token's maximum.
                        {
                            using kernels::residual_kernel;
                            std::vector<int32_t> win_v(num_query_tokens), win_b(num_query_tokens);
                            const float av = kernels::residual_maxsim_argmax_vnni(
                                doc, queries.data(), num_query_tokens, &prepared, win_v.data());
                            check(!std::memcmp(&av, &v, 4), "argmax vnni: score differs from vnni");
                            const float plain_b = kernels::residual_maxsim_blocked(
                                doc, queries.data(), num_query_tokens);
                            const float ab = kernels::residual_maxsim_argmax_blocked(
                                doc, queries.data(), num_query_tokens, win_b.data());
                            check(!std::memcmp(&ab, &plain_b, 4),
                                  "argmax blocked: score differs from blocked");
                            std::vector<uint8_t> one(code_bytes + 4);
                            auto pair = [&](size_t q, size_t t, residual_kernel kernel) {
                                std::memcpy(
                                    one.data(), records.data() + t * code_bytes, code_bytes);
                                std::memcpy(one.data() + code_bytes,
                                            records.data() + count * code_bytes + t * 4,
                                            4);
                                const kernels::residual_document single{
                                    1, dim, bits, one.data(), doc.sign_words + t * dim / 8};
                                return kernels::residual_maxsim(
                                    single, queries.data() + q, 1, kernel);
                            };
                            for (size_t q = 0; q < num_query_tokens; ++q)
                                for (auto [w, kernel] :
                                     {std::pair{win_v[q], residual_kernel::kVnni},
                                      std::pair{win_b[q], residual_kernel::kBlocked}}) {
                                    check(w >= 0 && size_t(w) < count,
                                          "argmax: winner out of range");
                                    float top_score = -std::numeric_limits<float>::infinity();
                                    for (size_t t = 0; t < count; ++t)
                                        top_score = std::max(top_score, pair(q, t, kernel));
                                    check(pair(q, size_t(w), kernel) == top_score,
                                          "argmax: the winner is not a maximum");
                                    for (size_t t = 0; t < size_t(w); ++t)
                                        check(pair(q, t, kernel) < top_score,
                                              "argmax: not the first maximum");
                                }
                            if (kernels::residual_amx_available()) {
                                std::vector<int32_t> win_a(num_query_tokens),
                                    win_a8(num_query_tokens);
                                const float aa =
                                    kernels::residual_maxsim_argmax_amx(doc,
                                                                        queries.data(),
                                                                        num_query_tokens,
                                                                        16,
                                                                        &prepared,
                                                                        win_a.data());
                                check(!std::memcmp(&aa, &v, 4) && win_a == win_v,
                                      "argmax amx: score or winners differ from vnni's");
                                const float m8 = kernels::residual_maxsim_amx(
                                    doc, queries.data(), num_query_tokens, 8, &prepared8);
                                const float a8 =
                                    kernels::residual_maxsim_argmax_amx(doc,
                                                                        queries.data(),
                                                                        num_query_tokens,
                                                                        8,
                                                                        &prepared8,
                                                                        win_a8.data());
                                check(!std::memcmp(&a8, &m8, 4),
                                      "argmax amx8: score differs from amx8");
                                for (size_t q = 0; q < num_query_tokens; ++q)
                                    check(win_a8[q] >= 0 && size_t(win_a8[q]) < count,
                                          "argmax amx8: winner out of range");
                            }
                        }
                        bool rejected = false;
                        try {
                            kernels::residual_maxsim_vnni(
                                doc, queries.data(), num_query_tokens, &prepared8);
                        } catch (const std::invalid_argument&) {
                            rejected = true;
                        }
                        check(rejected, "a layout with other query bits is rejected");
                        check(std::abs(double(v) - double(b)) <= bound,
                              "vnni residual score outside the quantization bound");
                        worst_int = std::max(worst_int, std::abs(double(v) - double(b)) / scale);
                        if (kernels::residual_amx_available()) {
                            const float m =
                                kernels::residual_maxsim_amx(doc, queries.data(), num_query_tokens);
                            check(!std::memcmp(&m, &v, 4), "amx and vnni scores differ");
                            // The int8 query (amx8): the same bound with qmax 127. The layout
                            // cache keys on the query bits, so amx afterwards gets int16 again.
                            const float m8 =
                                kernels::residual_maxsim(doc,
                                                         queries.data(),
                                                         num_query_tokens,
                                                         kernels::residual_kernel::kAmx8);
                            check(std::abs(double(m8) - double(b)) <=
                                      1e-6 * scale + (bound - 1e-6 * scale) * qmax / 127,
                                  "amx8 residual score outside the int8 quantization bound");
                            worst_int8 =
                                std::max(worst_int8, std::abs(double(m8) - double(b)) / scale);
                            const float again =
                                kernels::residual_maxsim_amx(doc, queries.data(), num_query_tokens);
                            check(!std::memcmp(&again, &m, 4), "amx after amx8 differs");
                            const float mp =
                                kernels::residual_maxsim(doc,
                                                         queries.data(),
                                                         num_query_tokens,
                                                         kernels::residual_kernel::kAmx,
                                                         &prepared);
                            const float m8p =
                                kernels::residual_maxsim(doc,
                                                         queries.data(),
                                                         num_query_tokens,
                                                         kernels::residual_kernel::kAmx8,
                                                         &prepared8);
                            check(!std::memcmp(&mp, &m, 4) && !std::memcmp(&m8p, &m8, 4),
                                  "amx with a prepared layout differs");
                            // Every AMX schedule (--amx-schedule) returns the optimized schedule's
                            // scores bit for bit.
                            for (auto schedule : {kernels::amx_schedule::kDecodeFirst,
                                                  kernels::amx_schedule::kNaive}) {
                                kernels::set_amx_schedule(schedule);
                                const float ms = kernels::residual_maxsim_amx(
                                    doc, queries.data(), num_query_tokens);
                                const float m8s =
                                    kernels::residual_maxsim(doc,
                                                             queries.data(),
                                                             num_query_tokens,
                                                             kernels::residual_kernel::kAmx8);
                                kernels::set_amx_schedule(kernels::amx_schedule::kOptimized);
                                check(!std::memcmp(&ms, &m, 4) && !std::memcmp(&m8s, &m8, 4),
                                      "an amx schedule changes the residual score");
                            }
                            ++amx_cases;
                        }
                    }
                }
                // A changed query must not reuse the cached layout.
                rotated[0] += 1.f;
                queries[0] = query_object(rotated.data(), dim, bits);
                if (count) {
                    const float a = search::score_disk_residual_scalar(index,
                                                                       first,
                                                                       count,
                                                                       records.data(),
                                                                       queries.data(),
                                                                       num_query_tokens,
                                                                       nullptr,
                                                                       bits);
                    const float b = search::score_disk_residual_blocked(index,
                                                                        first,
                                                                        count,
                                                                        records.data(),
                                                                        queries.data(),
                                                                        num_query_tokens,
                                                                        nullptr,
                                                                        bits);
                    // A stale cached layout would be off by far more than rounding.
                    check(std::abs(double(a) - double(b)) < 1e-6 * summed_magnitude(),
                          "stale query layout");
                }
            }
    // residual_cov_variance against a double-precision loop: random winners (some shared), factors
    // and a symmetric V. Above 64 query tokens the kernel takes its loop fallback.
    for (size_t num_query_tokens : {1, 5, 16, 17, 32, 40, 64, 70}) {
        const size_t lanes = (num_query_tokens + 15) / 16 * 16, count = 1 + num_query_tokens / 3;
        std::vector<int32_t> winner(num_query_tokens);
        std::vector<float> factors(count), V(num_query_tokens * lanes, 0.f);
        for (auto& w : winner)
            w = int32_t(rng() % count);
        for (auto& f : factors)
            f = 0.01f + 0.01f * float(rng() % 100);
        for (size_t a = 0; a < num_query_tokens; ++a)
            for (size_t b = 0; b <= a; ++b)
                V[a * lanes + b] = V[b * lanes + a] = normal(rng);
        double ref = 0, mag = 0;
        for (size_t a = 0; a < num_query_tokens; ++a)
            for (size_t b = 0; b < num_query_tokens; ++b)
                if (winner[a] == winner[b]) {
                    const double term =
                        double(factors[winner[a]]) * factors[winner[a]] * V[a * lanes + b];
                    ref += term, mag += std::abs(term);
                }
        const float got = kernels::residual_cov_variance(
            winner.data(), factors.data(), V.data(), num_query_tokens, lanes);
        check(std::abs(double(got) - ref) <= 1e-5 * (mag + 1e-12),
              "residual_cov_variance differs from plain loops");
    }
    mars::print_line(
        "{cases} cases, worst difference relative to the summed magnitude {worst:.3g} (float vs scalar "
        "reference {worst_ref:.3g}, int16 backends {worst_int:.3g}), {amx_cases} amx == vnni (int8 amx8 "
        "{worst_int8:.3g})",
        "cases"_a = cases,
        "worst"_a = worst,
        "worst_ref"_a = worst_ref,
        "worst_int"_a = worst_int,
        "amx_cases"_a = amx_cases,
        "worst_int8"_a = worst_int8);
}
