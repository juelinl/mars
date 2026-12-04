// kernels/refine/one_bit_amx.hpp, the FastScan AMX refinement, on random packed codes; skipped
// without AMX. Bit for bit: scores equal a scalar evaluation of the same integer formula
// fma(acc, s_q, -cb1_q) * f_t for int16 and int8 queries; maxsim equals the sign-word kernel
// one_bit_maxsim_amx and maxsim_signs; select() reproduces the chosen tokens' scores; null factors
// equal factors all 1. Covers partial 16- and 32-token blocks, 1-40 query tokens, and dimensions
// 128 and 256.
#include <fmt/format.h>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "core/print.hpp"
#include "core/query.hpp"
#include "core/rabitq/fastscan.hpp"
#include "kernels/refine/one_bit_amx.hpp"
#include "kernels/rerank/query_layout.hpp"
#include "kernels/rerank/residual.hpp"
#include "kernels/signs/unpack_signs.hpp"
using namespace mars;
namespace amx = mars::kernels::fastscan_amx;
using namespace fmt::literals;

namespace mars::test {

void check(bool x, const std::string& what) {
    if (!x)
        throw std::runtime_error(what);
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    if (!kernels::residual_amx_available()) {
        mars::print_line("AMX-INT8 unavailable: skipped");
        return 0;
    }
    std::mt19937 rng(26092026);
    std::normal_distribution<float> normal(0.f, 1.f);
    size_t cases = 0;
    for (size_t dim : {128, 256})
        for (size_t nq : {1, 5, 16, 17, 32, 40})
            for (size_t count : {1, 7, 15, 16, 17, 31, 32, 33, 100}) {
                const size_t stride = dim / 8;
                std::vector<uint8_t> codes(count * stride);
                for (auto& b : codes)
                    b = uint8_t(rng());
                std::vector<uint8_t> blocks((count + 31) / 32 * 32 * stride);
                rabitq::fastscan::pack_codes(dim, codes.data(), count, blocks.data());
                std::vector<float> factors(count);
                for (auto& f : factors)
                    f = 0.1f + std::abs(normal(rng));
                std::vector<float> rotated(nq * dim);
                for (auto& x : rotated)
                    x = normal(rng);
                std::vector<query_object> tokens;
                for (size_t q = 0; q < nq; ++q)
                    tokens.emplace_back(rotated.data() + q * dim, dim, 1);
                amx::queries prepared;
                amx::prepare(tokens.data(), nq, dim, prepared);
                std::vector<float> scores(nq * count);
                amx::score(prepared, blocks.data(), count, factors.data(), scores.data(), count);
                // Scalar evaluation of the same integer formula; q16 rebuilds the int16 query value
                // from its high and low bytes in the tile layout.
                const size_t chunks = dim / 64;
                auto q16 = [&](size_t q, size_t d) {
                    const size_t at = ((q / 16) * chunks + d / 64) * 1024 + (q % 16) * 64 + d % 64;
                    return 256 * int32_t(prepared.high[at]) + int32_t(prepared.low[at]);
                };
                for (size_t q = 0; q < nq; ++q)
                    for (size_t t = 0; t < count; ++t) {
                        int32_t acc = 0;
                        for (size_t d = 0; d < dim; ++d)
                            if ((codes[t * stride + d / 8] >> (d % 8)) & 1)
                                acc += q16(q, d);
                        const float want =
                            std::fma(float(acc), prepared.scale[q], -prepared.cb1[q]) * factors[t];
                        check(!std::memcmp(&want, &scores[q * count + t], 4),
                              "score differs from the scalar formula");
                    }
                // maxsim equals the sign-word AMX refinement.
                std::vector<uint64_t> words(count * dim / 64);
                kernels::unpack_packed_signs(
                    blocks.data(), stride, 0, count, reinterpret_cast<uint8_t*>(words.data()));
                check(!std::memcmp(words.data(), codes.data(), codes.size()),
                      "unpacking round trip");
                const float a = amx::maxsim(prepared, blocks.data(), count, factors.data());
                const float b = kernels::one_bit_maxsim_amx(
                    words.data(), factors.data(), count, dim, tokens.data(), nq);
                check(!std::memcmp(&a, &b, 4), "maxsim differs from one_bit_maxsim_amx");
                // Token-major records (flat block 8): maxsim_signs equals maxsim. The codes hold
                // exactly count tokens, so a read past the record faults under ASan.
                const float c = amx::maxsim_signs(prepared, codes.data(), count, factors.data());
                check(!std::memcmp(&a, &c, 4), "maxsim_signs differs from maxsim");
                // A selection scores as the chosen rows.
                std::vector<size_t> ids;
                for (size_t q = nq; q-- > 0;)
                    if (q % 3 != 1)
                        ids.push_back(q);
                amx::queries chosen;
                amx::select(prepared, ids.data(), ids.size(), chosen);
                std::vector<float> part(ids.size() * count);
                amx::score(chosen, blocks.data(), count, factors.data(), part.data(), count);
                for (size_t i = 0; i < ids.size(); ++i)
                    check(!std::memcmp(
                              part.data() + i * count, scores.data() + ids[i] * count, 4 * count),
                          "selected scores differ");
                // int8 query: the same formula with the int8 values in the high bytes only, one
                // tile product per 64-dimension chunk.
                amx::queries eight;
                amx::prepare(tokens.data(), nq, dim, eight, 8);
                check(eight.low.empty(), "int8 query keeps no low bytes");
                amx::score(eight, blocks.data(), count, factors.data(), scores.data(), count);
                for (size_t q = 0; q < nq; ++q)
                    for (size_t t = 0; t < count; ++t) {
                        int32_t acc = 0;
                        for (size_t d = 0; d < dim; ++d)
                            if ((codes[t * stride + d / 8] >> (d % 8)) & 1)
                                acc += eight.high[((q / 16) * chunks + d / 64) * 1024 +
                                                  (q % 16) * 64 + d % 64];
                        const float want =
                            std::fma(float(acc), eight.scale[q], -eight.cb1[q]) * factors[t];
                        check(!std::memcmp(&want, &scores[q * count + t], 4),
                              "int8 score differs from the formula");
                    }
                {
                    const float e = amx::maxsim(eight, blocks.data(), count, factors.data());
                    const float f = amx::maxsim_signs(eight, codes.data(), count, factors.data());
                    check(!std::memcmp(&e, &f, 4), "int8 maxsim_signs differs from maxsim");
                }
                // Null factors equal factors all 1 in every kernel, at both query precisions.
                {
                    const std::vector<float> ones(count, 1.f);
                    for (const amx::queries* qs : {&prepared, &eight}) {
                        const float one = amx::maxsim(*qs, blocks.data(), count, ones.data());
                        const float x = amx::maxsim(*qs, blocks.data(), count, nullptr);
                        const float y = amx::maxsim_signs(*qs, codes.data(), count, nullptr);
                        check(!std::memcmp(&one, &x, 4) && !std::memcmp(&one, &y, 4),
                              "constant factor differs (maxsim)");
                    }
                    const float one = kernels::one_bit_maxsim_amx(
                        words.data(), ones.data(), count, dim, tokens.data(), nq);
                    const float x = kernels::one_bit_maxsim_amx(
                        words.data(), nullptr, count, dim, tokens.data(), nq);
                    check(!std::memcmp(&one, &x, 4),
                          "constant factor differs (one_bit_maxsim_amx)");
                }
                amx::select(eight, ids.data(), ids.size(), chosen);
                amx::score(chosen, blocks.data(), count, factors.data(), part.data(), count);
                for (size_t i = 0; i < ids.size(); ++i)
                    check(!std::memcmp(
                              part.data() + i * count, scores.data() + ids[i] * count, 4 * count),
                          "selected int8 scores differ");
                ++cases;
            }
    mars::print_line(
        "{cases} cases: scores match the scalar formula, maxsim == one_bit_maxsim_amx == maxsim_signs, selection "
        "exact; int8 exact; null factors == factors all 1 everywhere",
        "cases"_a = cases);
}
