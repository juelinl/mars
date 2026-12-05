// Nearest-centroid kernels (kernels/gemm/nearest.hpp) against a double-precision brute force, at
// query and centroid counts around the 8/16/32 blocking edges and the chunk boundaries. fp32 must
// return the exact top-m ids (ties within 1e-4); the bf16 back ends must return ids whose exact
// scores lie within the bf16 rounding bound of the exact m-th score. Then hierarchical k-means on
// clustered data: greedy assignment with every parent probed equals exhaustive assignment.
// Unavailable back ends are skipped.
#include "kernels/gemm/nearest.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include "construction/hkm.hpp"
#include "core/print.hpp"
using namespace mars;
namespace nearest = mars::kernels::nearest;
using namespace fmt::literals;

namespace mars::test {

void check(bool x, const std::string& what) {
    if (!x)
        throw std::runtime_error(what);
}

void run(nearest::backend kind,
         size_t num_query_tokens,
         size_t count,
         size_t dim,
         size_t m,
         std::mt19937& rng) {
    std::normal_distribution<float> g;
    std::vector<float> q(num_query_tokens * dim), c(count * dim);
    for (auto& v : q)
        v = g(rng);
    for (auto& v : c)
        v = g(rng);
    nearest::packed_centroids packed;
    nearest::pack(c.data(), count, dim, kind, packed);
    std::vector<uint16_t> qb(num_query_tokens * dim);
    nearest::to_bf16(q.data(), qb.data(), q.size());
    std::vector<float> scores(num_query_tokens * m);
    std::vector<uint32_t> ids(num_query_tokens * m);
    const void* queries = nearest::uses_bf16(kind) ? static_cast<const void*>(qb.data()) : q.data();
    nearest::top_m(packed, queries, num_query_tokens, m, scores.data(), ids.data());
    const std::string tag = std::string(nearest::name(kind)) +
                            " nq=" + std::to_string(num_query_tokens) +
                            " count=" + std::to_string(count) + " m=" + std::to_string(m);
    for (size_t i = 0; i < num_query_tokens; ++i) {
        std::vector<double> exact(count);
        double qn = 0, cmax = 0;
        for (size_t k = 0; k < dim; ++k)
            qn += double(q[i * dim + k]) * q[i * dim + k];
        for (size_t j = 0; j < count; ++j) {
            double s = 0, n = 0;
            for (size_t k = 0; k < dim; ++k) {
                s += double(q[i * dim + k]) * c[j * dim + k];
                n += double(c[j * dim + k]) * c[j * dim + k];
            }
            exact[j] = n - 2 * s;
            cmax = std::max(cmax, n);
        }
        std::vector<double> sorted = exact;
        std::sort(sorted.begin(), sorted.end());
        const size_t have = std::min(m, count);
        // bf16 keeps 8 significant bits, so |q.c| errs by at most 2 * 2^-8 |q||c|.
        const double tol = nearest::uses_bf16(kind)
                               ? 4 * 2 * std::ldexp(1.0, -8) * std::sqrt(qn * cmax) + 1e-3
                               : 1e-4 * (1 + std::abs(sorted[have - 1]));
        for (size_t r = 0; r < m; ++r) {
            const uint32_t id = ids[i * m + r];
            if (r >= have) {
                check(id == UINT32_MAX && std::isinf(scores[i * m + r]),
                      tag + ": missing entry not empty");
                continue;
            }
            check(id < count, tag + ": id out of range");
            check(exact[id] <= sorted[have - 1] + tol, tag + ": id outside the exact top-m");
            check(std::abs(scores[i * m + r] - exact[id]) <= tol, tag + ": score differs");
            if (r)
                check(scores[i * m + r - 1] <= scores[i * m + r], tag + ": not ascending");
            for (size_t u = 0; u < r; ++u)
                check(ids[i * m + u] != id, tag + ": duplicate id");
        }
    }
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        std::mt19937 rng(7);
        const nearest::backend kinds[] = {
            nearest::backend::kFp32, nearest::backend::kAvx512Bf16, nearest::backend::kAmx};
        for (auto kind : kinds)
            if (!nearest::available(kind))
                mars::print_line("{kernel} unavailable: its cases skipped",
                                 "kernel"_a = nearest::name(kind));
        for (auto kind : kinds) {
            if (!nearest::available(kind))
                continue;
            for (size_t num_query_tokens : {1, 7, 8, 9, 16, 31, 32, 33, 70})
                for (size_t count : {1, 15, 16, 17, 32, 33, 100, 1023, 1025, 2049, 4100})
                    for (size_t m : {1, 4, 32})
                        run(kind, num_query_tokens, count, 128, m, rng);
            run(kind, 40, 300, 32, 3, rng);
            run(kind, 40, 300, 256, 5, rng);
        }
        // HKM on well-separated blobs: probing every parent makes the greedy assignment exhaustive.
        for (auto kind : kinds) {
            if (!nearest::available(kind))
                continue;
            const size_t dim = 128, blobs = 64, per = 200, n = blobs * per;
            std::normal_distribution<float> g;
            std::vector<float> centers(blobs * dim), x(n * dim);
            for (auto& v : centers)
                v = 10 * g(rng);
            for (size_t i = 0; i < n; ++i)
                for (size_t k = 0; k < dim; ++k)
                    x[i * dim + k] = centers[(i % blobs) * dim + k] + g(rng);
            construction::hkm_options o;
            o.parents = 8;
            o.leaves = 100;
            o.coarse_iters = o.leaf_iters = 10;
            o.kind = kind;
            const auto model = construction::train_hkm(x.data(), n, dim, o, nullptr);
            check(model.leaf_count() == 100 && model.first_leaf.back() == 100, "hkm: leaf count");
            for (size_t p = 0; p < o.parents; ++p)
                check(model.first_leaf[p + 1] > model.first_leaf[p], "hkm: empty parent");
            const construction::row_block rows(x.data(), n, dim, kind);
            std::vector<uint32_t> greedy(n), exact(n);
            std::vector<float> gs(n), es(n);
            construction::assign(model, rows, o.parents, greedy.data(), gs.data());
            construction::assign_exact(model, rows, exact.data(), es.data());
            for (size_t i = 0; i < n; ++i)
                check(greedy[i] == exact[i] || gs[i] == es[i],
                      "hkm: full-probe greedy differs from exhaustive");
            check(model.leaf_objective < model.coarse_objective,
                  "hkm: leaves do not refine the coarse level");
        }
        mars::print_line("nearest kernels and hkm: ok");
        return 0;
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
