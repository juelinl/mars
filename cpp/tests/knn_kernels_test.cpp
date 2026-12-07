// construction/knn_kernels.hpp: the kNN graph's Chamfer scorers against the portable scorer, bit
// for bit, with 128-bit codes (128-dimensional corpora) and 64-bit codes (64 dimensions: signs_high
// 0). Every available SIMD kernel (AMX-INT8, AVX-512 popcount, LUT) on random documents of 1..300
// tokens: several 64-token LUT blocks, partial blocks, padded tails. The portable scorer is checked
// against the one-bit Chamfer formula written out here.
#include "construction/knn_kernels.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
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

// Chamfer of documents x and y from the one-bit estimates (D - 2 hamming) ginv_x ginv_y / D, in the
// portable scorer's order of operations.
float chamfer_reference(const kernels::chamfer::corpus& c, size_t x, size_t y) {
    const size_t lx = c.length[x], ly = c.length[y], sx = c.first_token[x], sy = c.first_token[y];
    std::vector<float> xmax(lx, -INFINITY), ymax(ly, -INFINITY);
    for (size_t i = 0; i < lx; ++i)
        for (size_t j = 0; j < ly; ++j) {
            const int h = __builtin_popcountll(c.signs_low[sx + i] ^ c.signs_low[sy + j]) +
                          __builtin_popcountll(c.signs_high[sx + i] ^ c.signs_high[sy + j]);
            const float s = float(int(c.dim) - 2 * h) *
                            (c.inverse_gamma[sx + i] * (c.inverse_gamma[sy + j] / float(c.dim)));
            xmax[i] = std::max(xmax[i], s), ymax[j] = std::max(ymax[j], s);
        }
    float a = 0, b = 0;
    for (float v : xmax)
        a += v;
    for (float v : ymax)
        b += v;
    return 0.5f * (a / float(lx) + b / float(ly));
}

// Every available kernel against the portable scorer, and the portable scorer against the
// formula, on random documents with `bits`-bit codes. Returns the pairs compared.
size_t compare_kernels(size_t bits) {
    std::mt19937_64 rng(7);
    kernels::chamfer::corpus c;
    c.dim = bits;
    const size_t docs = 160;
    c.docs = docs;
    size_t padded = 0, longest = 0;
    for (size_t d = 0; d < docs; ++d) {
        const size_t len = d < 8 ? d + 1 : 1 + rng() % 300;
        c.first_token.push_back(padded);
        c.length.push_back(len);
        padded += (len + 15) / 16 * 16;
        longest = std::max(longest, len);
    }
    c.signs_low.assign(padded + 16, 0);
    c.signs_high.assign(padded + 16, 0);
    c.inverse_gamma.assign(padded + 16, 0.f);
    std::uniform_real_distribution<float> g(0.5f, 3.f);
    for (size_t d = 0; d < docs; ++d)
        for (size_t t = 0; t < c.length[d]; ++t) {
            const uint64_t centre_lo = rng(), centre_hi = rng();
            c.signs_low[c.first_token[d] + t] = t % 3 ? rng() : centre_lo ^ (rng() & rng() & rng());
            const uint64_t high = t % 3 ? rng() : centre_hi ^ (rng() & rng());
            c.signs_high[c.first_token[d] + t] = bits == 128 ? high : 0;
            c.inverse_gamma[c.first_token[d] + t] = g(rng);
        }
    transpose_codes(c);
    const size_t max_padded = (longest + 15) / 16 * 16 + 16;
    size_t compared = 0;
    auto ref = make_scorer(c, chamfer_kernel::kPortable, max_padded);
    for (size_t x = 0; x < docs; x += 7)
        for (size_t y = 0; y < docs; y += 5) {
            ref->anchor(x);
            const float a = ref->score(x, y), b = chamfer_reference(c, x, y);
            check(std::memcmp(&a, &b, 4) == 0,
                  "portable score differs from the formula at " + std::to_string(x) + "," +
                      std::to_string(y) + " (" + std::to_string(bits) + "-bit codes)");
        }
    for (auto k : {chamfer_kernel::kAmx, chamfer_kernel::kAvx512, chamfer_kernel::kLut}) {
        if (!kernel_available(k)) {
            mars::print_line("knn kernels: {kernel} unavailable, skipped",
                             "kernel"_a = kernel_name(k));
            continue;
        }
        auto s = make_scorer(c, k, max_padded);
        for (size_t x = 0; x < docs; ++x) {
            ref->anchor(x);
            s->anchor(x);
            for (size_t y = 0; y < docs; y += 1 + x % 3) {
                const float a = ref->score(x, y), b = s->score(x, y);
                check(std::memcmp(&a, &b, 4) == 0,
                      std::string(kernel_name(k)) + " score differs at " + std::to_string(x) + "," +
                          std::to_string(y) + " (" + std::to_string(bits) + "-bit codes)");
                ++compared;
            }
        }
    }
    return compared;
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        const size_t compared = compare_kernels(128) + compare_kernels(64);
        mars::print_line(
            "knn kernels: {compared} pair scores equal the portable scorer's bit for bit",
            "compared"_a = compared);
        return 0;
    } catch (const std::exception& e) {
        mars::print_stderr("knn_kernels_test: {error}", "error"_a = e.what());
        return 1;
    }
}
