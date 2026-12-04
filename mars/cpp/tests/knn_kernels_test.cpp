// construction/knn_kernels.hpp: the kNN graph's Chamfer scorers against the portable scorer, bit
// for bit. Every available SIMD kernel (AMX-INT8, AVX-512 popcount, LUT), with and without factors,
// on random documents of 1..300 tokens: several 64-token LUT blocks, partial blocks, padded tails.
#include "construction/knn_kernels.hpp"
#include <fmt/format.h>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include "core/print.hpp"
#include "kernels/chamfer/corpus.hpp"
using namespace mars;
using namespace mars::construction::knn_detail;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        std::mt19937_64 rng(7);
        kernels::chamfer::corpus c;
        const size_t docs = 160;
        c.docs = docs;
        size_t padded = 0, longest = 0;
        for (size_t d = 0; d < docs; ++d) {
            const size_t len = d < 8 ? d + 1 : 1 + rng() % 300;
            c.start.push_back(padded);
            c.len.push_back(len);
            padded += (len + 15) / 16 * 16;
            longest = std::max(longest, len);
        }
        c.lo.assign(padded + 16, 0);
        c.hi.assign(padded + 16, 0);
        c.ginv.assign(padded + 16, 0.f);
        std::uniform_real_distribution<float> g(0.5f, 3.f);
        for (size_t d = 0; d < docs; ++d)
            for (size_t t = 0; t < c.len[d]; ++t) {
                const uint64_t centre_lo = rng(), centre_hi = rng();
                c.lo[c.start[d] + t] = t % 3 ? rng() : centre_lo ^ (rng() & rng() & rng());
                c.hi[c.start[d] + t] = t % 3 ? rng() : centre_hi ^ (rng() & rng());
                c.ginv[c.start[d] + t] = g(rng);
            }
        transpose_codes(c);
        const size_t max_padded = (longest + 15) / 16 * 16 + 16;
        size_t compared = 0;
        for (const bool constant : {false, true}) {
            auto ref = make_scorer(c, chamfer_kernel::portable, constant, max_padded);
            for (auto k : {chamfer_kernel::amx, chamfer_kernel::avx512, chamfer_kernel::lut}) {
                if (!kernel_available(k)) {
                    mars::print_line("knn kernels: {kernel} unavailable, skipped",
                                     "kernel"_a = kernel_name(k));
                    continue;
                }
                auto s = make_scorer(c, k, constant, max_padded);
                for (size_t x = 0; x < docs; ++x) {
                    ref->anchor(x);
                    s->anchor(x);
                    for (size_t y = 0; y < docs; y += 1 + x % 3) {
                        const float a = ref->score(x, y), b = s->score(x, y);
                        check(std::memcmp(&a, &b, 4) == 0,
                              std::string(kernel_name(k)) + " score differs at " +
                                  std::to_string(x) + "," + std::to_string(y));
                        if (!constant) {
                            const float e = ref->exact(x, y), f = s->exact(x, y);
                            check(std::memcmp(&e, &f, 4) == 0,
                                  std::string(kernel_name(k)) + " exact differs");
                        }
                        ++compared;
                    }
                }
            }
        }
        mars::print_line(
            "knn kernels: {compared} pair scores equal the portable scorer's bit for bit",
            "compared"_a = compared);
        return 0;
    } catch (const std::exception& e) {
        mars::print_stderr("knn_kernels_test: {error}", "error"_a = e.what());
        return 1;
    }
}
