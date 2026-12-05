// 1-bit MaxSim over cached FastScan blocks (kernels/refine/one_bit_avx512.hpp,
// score_documents_1bit) at query batch sizes 1 to 32, against a scalar loop over accumulate_hacc,
// bit for bit, for documents at every offset and length around the 32-token blocks. The four-query
// fused accumulator (accumulate_hacc_queries) must equal four single-query accumulations exactly.
#include <fmt/format.h>
#include <omp.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include "core/print.hpp"
#include "kernels/refine/one_bit_avx512.hpp"
#include "search/ivf_store.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
using namespace fmt::literals;

namespace mars::test {

// A stand-in for the IVF tier's cache: 1-bit codes in 32-token FastScan blocks (dim * 4 bytes each)
// and one factor per token.
struct fake_cache {
    size_t dim;
    std::vector<uint8_t> codes;
    std::vector<float> scale;

    const uint8_t* batch_codes(size_t b) const { return codes.data() + b * dim * 4; }

    const float* factors() const { return scale.data(); }
};

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        using namespace mars;
        using namespace mars::kernels;
        using namespace mars::search;
        std::mt19937 rng(592);
        std::uniform_real_distribution<float> f(-1, 1);
        size_t cases = 0;
        for (size_t dim : {size_t(64), size_t(128), size_t(256)})
            for (size_t num_query_tokens :
                 {size_t(3), size_t(8), size_t(32), size_t(33), size_t(64)}) {
                std::vector<float> vectors(num_query_tokens * dim);
                for (auto& x : vectors)
                    x = f(rng);
                std::vector<query_object> qs(num_query_tokens);
                std::vector<std::unique_ptr<mars::rabitq::Lut<float>>> luts;
                for (size_t q = 0; q < num_query_tokens; ++q) {
                    qs[q].cb1_sumq = f(rng);
                    luts.emplace_back(std::make_unique<mars::rabitq::Lut<float>>(
                        vectors.data() + q * dim, dim, true));
                }
                fake_cache cache;
                cache.dim = dim;
                cache.codes.resize(16 * dim * 4);
                cache.scale.resize(16 * 32);
                for (auto& x : cache.codes)
                    x = rng() % 256;
                for (auto& x : cache.scale)
                    x = std::abs(f(rng));
                for (size_t start :
                     {size_t(0), size_t(1), size_t(15), size_t(16), size_t(31), size_t(32)})
                    for (size_t length :
                         {size_t(1), size_t(15), size_t(31), size_t(32), size_t(33), size_t(127)}) {
                        float expected = 0;
                        alignas(64) int32_t accum[32];
                        for (size_t q = 0; q < num_query_tokens; ++q) {
                            float best = -std::numeric_limits<float>::infinity();
                            for (size_t b = start / 32; b <= (start + length - 1) / 32; ++b) {
                                mars::kernels::accumulate_hacc(
                                    cache.batch_codes(b), luts[q]->lut(), accum, dim);
                                for (size_t t = std::max(start, b * 32);
                                     t < std::min(start + length, b * 32 + 32);
                                     ++t) {
                                    float ip =
                                        luts[q]->delta() * float(accum[t % 32]) + luts[q]->sum_vl();
                                    best = std::max(best, (ip - qs[q].cb1_sumq) * cache.scale[t]);
                                }
                            }
                            expected += best;
                        }
                        for (float got :
                             {score_documents_1bit<1>(
                                  cache, dim, luts, qs.data(), num_query_tokens, start, length),
                              score_documents_1bit<2>(
                                  cache, dim, luts, qs.data(), num_query_tokens, start, length),
                              score_documents_1bit<4>(
                                  cache, dim, luts, qs.data(), num_query_tokens, start, length),
                              score_documents_1bit<8>(
                                  cache, dim, luts, qs.data(), num_query_tokens, start, length),
                              score_documents_1bit<16>(
                                  cache, dim, luts, qs.data(), num_query_tokens, start, length),
                              score_documents_1bit<32>(
                                  cache, dim, luts, qs.data(), num_query_tokens, start, length)}) {
                            if (std::memcmp(&got, &expected, sizeof(float)))
                                throw std::runtime_error("MaxSim score mismatch: nq=" +
                                                         std::to_string(num_query_tokens) +
                                                         " start=" + std::to_string(start) +
                                                         " length=" + std::to_string(length) +
                                                         " expected=" + std::to_string(expected) +
                                                         " got=" + std::to_string(got));
                            ++cases;
                        }
                    }
                // Each query's fused integer accumulator equals its single-query accumulation.
                const uint8_t* tables[4] = {
                    luts[0]->lut(), luts[1]->lut(), luts[2]->lut(), luts[0]->lut()};
                alignas(64) int32_t fused[4][32], single[32];
                accumulate_hacc_queries<4>(cache.batch_codes(0), tables, &fused[0][0], dim);
                for (size_t q = 0; q < 4; ++q) {
                    mars::kernels::accumulate_hacc(cache.batch_codes(0), tables[q], single, dim);
                    if (std::memcmp(single, fused[q], sizeof(single)))
                        throw std::runtime_error("Integer accumulator mismatch");
                }
            }
        mars::print_line(
            "PASS {cases} bit-identical MaxSim cases; batch 1/2/4/8/16/32, query tails, document "
            "boundaries; fused integer accumulator exact.",
            "cases"_a = cases);
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
