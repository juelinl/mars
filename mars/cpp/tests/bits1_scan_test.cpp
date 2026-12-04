// kernels/fastscan/fastscan_bits1_avx512.hpp: the 1-bit query tables and their 8-bit accumulation.
// In each 4-dimension codebook, entry e must be 4 - popcount(e ^ best entry). On random packed
// codes, accumulate_bits1 (1, 2 and 4 query tokens per load) must count, per token, the dimensions
// whose code bit agrees with the query's sign. Reference: the 16-bit FastScan (accumulate_hacc) of
// the +-1 sign query, whose sum over the set bits plus the query's number of negative signs is that
// count.
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>
#include "core/print.hpp"
#include "core/rabitq/lut.hpp"
#include "kernels/fastscan/fastscan_avx512.hpp"
#include "kernels/fastscan/fastscan_bits1_avx512.hpp"
using namespace mars;

namespace mars::test {

static void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    std::mt19937 random(9102026);
    std::normal_distribution<float> normal;
    for (size_t dim : {64, 128, 192})
        for (int trial = 0; trial < 50; ++trial) {
            std::vector<float> queries[4], signs[4];
            std::vector<uint8_t> tables[4];
            int negatives[4] = {};
            for (size_t q = 0; q < 4; ++q) {
                queries[q].resize(dim);
                signs[q].resize(dim);
                for (size_t d = 0; d < dim; ++d) {
                    queries[q][d] = normal(random);
                    signs[q][d] = queries[q][d] > 0 ? 1.0f : -1.0f;
                    negatives[q] += queries[q][d] <= 0;
                }
                tables[q] = kernels::bits1_tables(queries[q].data(), dim);
                for (size_t c = 0; c < dim / 4; ++c) {
                    const uint8_t* t = tables[q].data() + (c / 4) * 64 + (c % 4) * 16;
                    size_t best = 0;
                    for (size_t e = 0; e < 16; ++e)
                        if (t[e] > t[best])
                            best = e;
                    for (size_t e = 0; e < 16; ++e)
                        check(t[e] == 4 - __builtin_popcount(unsigned(e ^ best)),
                              "table = 4 - popcount(code ^ best)");
                }
            }
            std::vector<uint8_t> codes(dim / 8 * 32);
            for (auto& b : codes)
                b = uint8_t(random());
            int32_t expected[4][32];
            for (size_t q = 0; q < 4; ++q) {
                rabitq::Lut<float> lut(signs[q].data(), dim, true);
                int32_t acc[32];
                kernels::accumulate_hacc(codes.data(), lut.lut(), acc, dim);
                for (size_t i = 0; i < 32; ++i)
                    expected[q][i] =
                        int32_t(std::lround(lut.delta() * float(acc[i]) + lut.sum_vl())) +
                        negatives[q];
            }
            const uint8_t* t[4] = {
                tables[0].data(), tables[1].data(), tables[2].data(), tables[3].data()};
            alignas(64) int32_t one[32], two[64], four[128];
            for (size_t q = 0; q < 4; ++q) {
                kernels::accumulate_bits1<1>(codes.data(), t + q, one, dim);
                for (size_t i = 0; i < 32; ++i)
                    check(one[i] == expected[q][i], "1-token matches");
            }
            kernels::accumulate_bits1<2>(codes.data(), t + 1, two, dim);
            kernels::accumulate_bits1<4>(codes.data(), t, four, dim);
            for (size_t i = 0; i < 32; ++i) {
                check(two[i] == expected[1][i] && two[32 + i] == expected[2][i], "2-token matches");
                for (size_t q = 0; q < 4; ++q)
                    check(four[q * 32 + i] == expected[q][i], "4-token matches");
            }
        }
    mars::print_line("bits1 FastScan matches the sign agreement counts");
}
