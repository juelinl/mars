// Residual scale search (core/rescale.hpp) on Gaussian, heavy-tailed and sparse vectors at every
// ex-code width. The sorted sweep must choose the heap sweep's scale, so quantize_ex codes are
// identical. The grid search must match a one-scale-at-a-time reference bit for bit and keep at
// least 1 - 1e-3 of the heap's cosine on Gaussian vectors, which the rotation produces; on the
// other inputs its worst ratio is only reported. A zero vector encodes with factor 0 everywhere.
#include "core/rescale.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "config/settings.hpp"
#include "core/ordered_sum.hpp"
#include "core/print.hpp"
#include "core/quantization.hpp"
#include "core/rabitq/defines.hpp"
#include "search/stages/rerank/residual_format.hpp"
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}

std::vector<uint8_t> codes(const std::vector<float>& x, size_t bits, const char* search) {
    std::vector<uint8_t> out(x.size());
    quantize_ex(x.data(), out.data(), x.size(), bits, parse_scale_search(search));
    return out;
}

// Cosine between |x| and the magnitudes the stored codes represent (code + 0.5, sign folded).
double cosine(const std::vector<float>& x, const std::vector<uint8_t>& c, size_t bits) {
    const int top = (1 << bits) - 1;
    double num = 0, den = 0, norm = 0;
    for (size_t d = 0; d < x.size(); ++d) {
        const double o = (x[d] < 0 ? top - c[d] : c[d]) + 0.5;
        num += o * std::abs(x[d]);
        den += o * o;
        norm += double(x[d]) * x[d];
    }
    return num / std::sqrt(den * norm);
}

// A scalar reference for the grid search: score_at at every grid scale, then the sorted sweep
// within two cells of the best one. Below 3 bits the grid search is the sorted sweep.
double reference_grid(const float* a,
                      size_t dim,
                      size_t bits,
                      std::vector<std::pair<double, uint32_t>>& events) {
    if (bits < 3)
        return rescale::sorted(a, dim, bits, events);
    const size_t cells = bits <= 4 ? 16 : 64, window = 2;
    double t_lo, t_hi;
    rescale::range(a, dim, bits, t_lo, t_hi);
    const double step = (t_hi - t_lo) / double(cells);
    double best = -1, best_t = t_lo;
    size_t best_g = 0;
    for (size_t g = 0; g <= cells; ++g) {
        const double t = t_lo + step * double(g);
        const double s = rescale::score_at(a, dim, bits, t);
        if (s > best)
            best = s, best_t = t, best_g = g;
    }
    const double lo = t_lo + step * (double(best_g) - double(window));
    const double hi = t_lo + step * (double(best_g) + double(window));
    const double t =
        rescale::sorted_sweep(a, dim, bits, std::max(lo, t_lo), std::min(hi, t_hi), events);
    return t > 0 ? t : best_t;
}
}  // namespace

// A zero vector, such as XTR's zero padding row: 1-bit factor 0, ex codes 0 for every scale search,
// ex factor 0 and residual record factor 0, without throwing.
void zero_vector() {
    for (size_t dim : {64, 128}) {
        const std::vector<float> zero(dim, 0.f);
        std::vector<uint64_t> one_bit(dim / 64);
        float factor = -1.f;
        encode_one_bit(zero.data(), dim, one_bit.data(), &factor);
        check(factor == 0.f, "zero vector: 1-bit factor");
        for (size_t bits = 1; bits <= 8; ++bits) {
            for (const char* search : {"heap", "grid", "sorted"}) {
                const auto c = codes(zero, bits, search);
                for (auto v : c)
                    check(v == 0, "zero vector: ex codes");
            }
            std::vector<uint8_t> ex(dim * bits / 8 + 8);
            factor = -1.f;
            encode_ex_bits(zero.data(), dim, bits, ex.data(), &factor);
            check(factor == 0.f, "zero vector: ex factor");
        }
        const std::vector<uint8_t> signs(dim / 8, 0);
        for (size_t bits : {4, 8}) {
            std::vector<uint8_t> rec(dim * bits / 8 + 4);
            search::residual_format::encode_record(
                zero.data(), dim, signs.data(), rec.data(), bits, parse_scale_search("grid"));
            float stored;
            std::memcpy(&stored, rec.data() + dim * bits / 8, 4);
            check(stored == 0.f, "zero vector: residual record factor");
        }
    }
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        zero_vector();
        mars::print_line("zero vector: factors 0 in every encoder");
        std::mt19937 rng(20260923);
        std::normal_distribution<float> normal(0.f, 1.f);
        std::student_t_distribution<float> heavy(2.f);
        size_t cases = 0;
        double worst = 1, worst_other = 1;
        for (size_t dim : {64, 128, 256})
            for (size_t bits = 1; bits <= 8; ++bits)
                for (int kind = 0; kind < 3; ++kind)
                    for (int trial = 0; trial < 60; ++trial) {
                        std::vector<float> x(dim);
                        for (auto& v : x) {
                            v = kind == 1 ? heavy(rng) : normal(rng);
                            if (kind == 2 && rng() % 4)
                                v *= 1e-3f;  // mostly tiny coordinates
                        }
                        // grid_scores, eight scales at a time, equals score_at bit for bit, and
                        // quantize_ex's grid codes equal the one-scale-at-a-time reference's.
                        {
                            std::vector<float> a(dim);
                            double norm = 0;
                            for (float v : x)
                                norm += double(v) * v;
                            for (size_t d = 0; d < dim; ++d)
                                a[d] = std::abs(x[d]) / float(std::sqrt(norm));
                            double t_lo, t_hi;
                            rescale::range(a.data(), dim, bits, t_lo, t_hi);
                            const double step = (t_hi - t_lo) / 64;
                            std::vector<double> got(65);
                            rescale::grid_scores(a.data(), dim, bits, t_lo, step, 65, got.data());
                            for (size_t g = 0; g <= 64; ++g)
                                check(got[g] == rescale::score_at(
                                                    a.data(), dim, bits, t_lo + step * double(g)),
                                      "grid_scores differs from score_at");
                            std::vector<std::pair<double, uint32_t>> events;
                            // |x| / ||x||, as quantize_ex normalizes (core/ordered_sum.hpp).
                            const float unit_norm = std::sqrt(ordered_squared_norm(x.data(), dim));
                            std::vector<float> unit(dim);
                            for (size_t d = 0; d < dim; ++d)
                                unit[d] = std::abs(x[d] / unit_norm);
                            const double t = reference_grid(unit.data(), dim, bits, events);
                            std::vector<uint8_t> want(dim);
                            const int top = (1 << bits) - 1;
                            for (size_t d = 0; d < dim; ++d) {
                                int c = std::min(int(t * unit[d] + rescale::kEps), top);
                                want[d] = uint8_t(x[d] < 0 ? (~c) & top : c);
                            }
                            if (*std::max_element(unit.begin(), unit.end()) > 0)
                                check(codes(x, bits, "grid") == want,
                                      "grid codes differ from the one-scale grid: dim " +
                                          std::to_string(dim) + " bits " + std::to_string(bits));
                        }
                        const auto heap = codes(x, bits, "heap");
                        check(codes(x, bits, "sorted") == heap,
                              "sorted codes differ: dim " + std::to_string(dim) + " bits " +
                                  std::to_string(bits) + " kind " + std::to_string(kind));
                        const double ratio =
                            cosine(x, codes(x, bits, "grid"), bits) / cosine(x, heap, bits);
                        (kind == 0 ? worst : worst_other) =
                            std::min(kind == 0 ? worst : worst_other, ratio);
                        ++cases;
                    }
        check(worst > 1 - 1e-3, "grid cosine ratio " + std::to_string(worst));
        mars::print_line(
            "rescale: {cases} vectors, sorted == heap, grid worst cosine ratio {worst:.6f} (gaussian), "
            "{worst_other:.6f} (heavy-tailed/sparse)",
            "cases"_a = cases,
            "worst"_a = worst,
            "worst_other"_a = worst_other);
    } catch (const std::exception& e) {
        mars::print_stderr("FAIL: {error}", "error"_a = e.what());
        return 1;
    }
}
