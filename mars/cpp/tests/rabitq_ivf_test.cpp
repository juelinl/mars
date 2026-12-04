// The RaBitQ IVF router (search/stages/routing/rabitq_ivf.hpp). On a synthetic router file: the
// loader rejects malformed files and files without the magic, such as RaBitQ-Library's own, and
// routes hold distinct valid ids independent of the worker count. On routers written by
// build_rabitq_ivf (1 + 4 and 1 + 8 bits): routes recover most exact nearest neighbours of
// near-duplicate queries, and the 1-bit scan query and the bf16 coarse back ends agree with the
// 16-bit scan and fp32 coarse layer.
#include "search/stages/routing/rabitq_ivf.hpp"
#include <fmt/format.h>
#include <unistd.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/print.hpp"
#include "core/query.hpp"
#include "kernels/query_luts.hpp"
#include "search/stages/routing/rabitq_ivf_builder.hpp"
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

constexpr size_t kDim = 128, kClusters = 24, kPoints = 3000, kExBits = 4;

struct file_options {
    uint64_t ex_bits = kExBits;
    bool identity = true, magic = true;
    size_t truncate = 0;
};

std::string write_index(const std::string& path, file_options o) {
    std::mt19937_64 rng(7);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::uniform_real_distribution<float> unit(0.05f, 1.f);
    std::vector<uint64_t> sizes(kClusters, kPoints / kClusters);
    sizes[0] += kPoints % kClusters;
    std::string bytes;
    auto put = [&](const void* p, size_t n) {
        bytes.append(static_cast<const char*>(p), n);
    };
    if (o.magic)
        put(search::kRouterMagic, sizeof(search::kRouterMagic));
    const uint64_t header[4] = {kPoints, kDim, kClusters, o.ex_bits};
    put(header, sizeof(header));
    const uint8_t rotator = 0, metric = 0;
    put(&rotator, 1);
    put(&metric, 1);
    put(sizes.data(), sizes.size() * 8);
    for (size_t i = 0; i < kDim; ++i)
        for (size_t j = 0; j < kDim; ++j) {
            const float x = i == j ? 1.f : o.identity ? 0.f : 0.01f;
            put(&x, 4);
        }
    for (size_t i = 0; i < kClusters * kDim; ++i) {
        const float x = normal(rng);
        put(&x, 4);
    }
    for (auto n : sizes)
        for (size_t b = 0; b < (n + 31) / 32; ++b) {
            for (size_t i = 0; i < kDim * 32 / 8; ++i) {
                const uint8_t c = uint8_t(rng());
                put(&c, 1);
            }
            for (int f = 0; f < 3; ++f)
                for (size_t j = 0; j < 32; ++j) {
                    const float x = f == 0 ? normal(rng) : unit(rng);
                    put(&x, 4);
                }
        }
    for (size_t p = 0; p < kPoints; ++p) {
        for (size_t i = 0; i < kDim * kExBits / 8; ++i) {
            const uint8_t c = uint8_t(rng());
            put(&c, 1);
        }
        const float add = normal(rng), rescale = unit(rng);
        put(&add, 4);
        put(&rescale, 4);
    }
    std::vector<uint32_t> ids(kPoints);
    std::iota(ids.begin(), ids.end(), 0u);
    std::shuffle(ids.begin(), ids.end(), rng);
    put(ids.data(), ids.size() * 4);
    std::ofstream(path, std::ios::binary)
        .write(bytes.data(), std::streamsize(bytes.size() - o.truncate));
    return path;
}

// Builds a router over clustered points labelled by their nearest centroid, routes perturbed points
// through every bucket and returns the recall of the exact 16 nearest neighbours. scan_bits 1 also
// checks the 1-bit scan query, scan_bits 16 the bf16 coarse back ends.
double built_recall(const std::string& path, size_t ex_bits, size_t scan_bits = 16) {
    constexpr size_t n = 4000, clusters = 16, k = 16, tokens = 32;
    std::mt19937_64 rng(5);
    std::normal_distribution<float> normal(0.f, 1.f), noise(0.f, 0.05f);
    std::vector<float> coarse(clusters * kDim), points(n * kDim);
    for (auto& x : coarse)
        x = normal(rng);
    std::vector<uint32_t> labels(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t c = rng() % clusters;
        for (size_t j = 0; j < kDim; ++j)
            points[i * kDim + j] = coarse[c * kDim + j] + 0.5f * normal(rng);
        float best = std::numeric_limits<float>::max();
        for (size_t c2 = 0; c2 < clusters; ++c2) {
            float d = 0;
            for (size_t j = 0; j < kDim; ++j)
                d += (points[i * kDim + j] - coarse[c2 * kDim + j]) *
                     (points[i * kDim + j] - coarse[c2 * kDim + j]);
            if (d < best)
                best = d, labels[i] = uint32_t(c2);
        }
    }
    search::build_rabitq_ivf(
        path, points.data(), n, kDim, coarse.data(), clusters, labels.data(), ex_bits);
    search::rabitq_ivf index(path);
    check(index.points() == n && index.clusters() == clusters && index.bits() == 1 + ex_bits,
          "built shape");
    std::vector<float> queries(tokens * kDim);
    for (size_t q = 0; q < tokens; ++q) {
        const size_t p = rng() % n;
        for (size_t j = 0; j < kDim; ++j)
            queries[q * kDim + j] = points[p * kDim + j] + noise(rng);
    }
    std::vector<query_object> objects;
    for (size_t q = 0; q < tokens; ++q)
        objects.emplace_back(queries.data() + q * kDim, kDim, 1);
    const kernels::query_lut_context luts(objects.data(), tokens, kDim);
    std::vector<std::vector<size_t>> routes;
    if (scan_bits == 1) {
        // With unbounded slack the 1-bit scan refines every candidate exactly, so its routes are
        // the 16-bit scan's up to the 16-bit tables' rounding of the 1-bit inner product.
        std::vector<std::vector<size_t>> wide, table;
        index.search(exec::team(2), queries.data(), luts, tokens, k, clusters, table);
        index.set_scan_query(1, 1e9f);
        index.search(exec::team(2), queries.data(), luts, tokens, k, clusters, wide);
        size_t same = 0;
        for (size_t q = 0; q < tokens; ++q) {
            std::set<size_t> a(table[q].begin(), table[q].end());
            for (size_t id : wide[q])
                same += a.count(id);
        }
        check(double(same) >= 0.995 * double(tokens * k),
              "1-bit scan with unbounded widening differs from the 16-bit scan");
        std::vector<std::vector<size_t>> one, many;
        index.set_scan_query(1, 2);
        index.search(exec::team(1), queries.data(), luts, tokens, k, clusters, one);
        index.search(exec::team(4), queries.data(), luts, tokens, k, clusters, many);
        check(one == many, "1-bit scan routes depend on the worker count");
    }
    // bf16 coarse back ends (ivf_coarse): routes independent of the worker count and nearly fp32's.
    if (scan_bits == 16)
        for (auto b :
             {search::ivf_coarse::backend::avx512_bf16, search::ivf_coarse::backend::amx_bf16}) {
            try {
                search::ivf_coarse::named(search::ivf_coarse::name(b));
            } catch (const std::invalid_argument&) {
                mars::print_line("router coarse {coarse} not available: not tested",
                                 "coarse"_a = search::ivf_coarse::name(b));
                continue;
            }
            std::vector<std::vector<size_t>> fp32, one, many;
            index.set_coarse(search::ivf_coarse::backend::fp32);
            index.search(exec::team(1), queries.data(), luts, tokens, k, 4, fp32);
            index.set_coarse(b);
            index.search(exec::team(1), queries.data(), luts, tokens, k, 4, one);
            index.search(exec::team(3), queries.data(), luts, tokens, k, 4, many);
            check(one == many, "bf16 coarse routes depend on the worker count");
            size_t same = 0;
            for (size_t q = 0; q < tokens; ++q) {
                std::set<size_t> a(fp32[q].begin(), fp32[q].end());
                for (size_t id : one[q])
                    same += a.count(id);
            }
            check(double(same) >= 0.98 * double(tokens * k), "bf16 coarse routes");
            index.set_coarse(search::ivf_coarse::backend::fp32);
        }
    index.search(exec::team(2), queries.data(), luts, tokens, k, clusters, routes);
    size_t hits = 0;
    for (size_t q = 0; q < tokens; ++q) {
        std::vector<std::pair<float, size_t>> exact(n);
        for (size_t p = 0; p < n; ++p) {
            float d = 0;
            for (size_t j = 0; j < kDim; ++j)
                d += (queries[q * kDim + j] - points[p * kDim + j]) *
                     (queries[q * kDim + j] - points[p * kDim + j]);
            exact[p] = {d, p};
        }
        std::partial_sort(exact.begin(), exact.begin() + k, exact.end());
        std::set<size_t> truth;
        for (size_t j = 0; j < k; ++j)
            truth.insert(exact[j].second);
        for (size_t id : routes[q])
            hits += truth.count(id);
    }
    return double(hits) / double(tokens * k);
}

bool loads(const std::string& path) {
    try {
        search::rabitq_ivf index(path);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        const std::string dir = "/tmp/rabitq_ivf_test_" + std::to_string(getpid());
        const std::string good = write_index(dir + "-good.bin", {});
        check(!loads(write_index(dir + "-bits.bin", {.ex_bits = 3})), "accepted a 1+3-bit index");
        check(!loads(write_index(dir + "-rot.bin", {.identity = false})),
              "accepted a non-identity rotation");
        check(!loads(write_index(dir + "-short.bin", {.truncate = 4})),
              "accepted a truncated index");
        check(!loads(write_index(dir + "-upstream.bin", {.magic = false})),
              "accepted a file without the magic");
        search::rabitq_ivf index(good);
        check(index.points() == kPoints && index.clusters() == kClusters && index.bits() == 5,
              "shape");
        std::mt19937_64 rng(11);
        std::normal_distribution<float> normal(0.f, 1.f);
        const exec::team serial(1), four(4);
        for (size_t tokens : {1, 7, 32}) {
            std::vector<float> rotated(tokens * kDim);
            for (auto& x : rotated)
                x = normal(rng);
            std::vector<query_object> queries;
            for (size_t q = 0; q < tokens; ++q)
                queries.emplace_back(rotated.data() + q * kDim, kDim, 1);
            const kernels::query_lut_context luts(queries.data(), tokens, kDim);
            for (size_t k : {1, 16, 100})
                for (size_t probes : {size_t(1), size_t(4), kClusters}) {
                    std::vector<std::vector<size_t>> one, many;
                    index.search(serial, rotated.data(), luts, tokens, k, probes, one);
                    index.search(four, rotated.data(), luts, tokens, k, probes, many);
                    check(one == many, "routes depend on the worker count");
                    for (const auto& route : one) {
                        check(route.size() == std::min(k, probes * (kPoints / kClusters)) ||
                                  route.size() == k,
                              "route length");
                        std::set<size_t> distinct(route.begin(), route.end());
                        check(distinct.size() == route.size(), "duplicate ids in a route");
                        for (size_t id : route)
                            check(id < kPoints, "invalid id");
                    }
                }
        }
        const double recall4 = built_recall(dir + "-built4.bin", 4),
                     recall8 = built_recall(dir + "-built8.bin", 8);
        const double signs4 = built_recall(dir + "-built4.bin", 4, 1);
        mars::print_line(
            "built routers: recall@16 1+4 bits {recall4:.3f} (1-bit scan query {signs4:.3f}), 1+8 bits "
            "{recall8:.3f}",
            "recall4"_a = recall4,
            "signs4"_a = signs4,
            "recall8"_a = recall8);
        check(recall4 > 0.9 && recall8 > 0.9 && signs4 > 0.9, "built router recall");
        for (const char* suffix : {"-good.bin",
                                   "-bits.bin",
                                   "-rot.bin",
                                   "-short.bin",
                                   "-upstream.bin",
                                   "-built4.bin",
                                   "-built8.bin"})
            std::remove((dir + suffix).c_str());
        mars::print_line("rabitq_ivf: loader checks and routing invariants pass");
    } catch (const std::exception& e) {
        mars::print_stderr("FAIL: {error}", "error"_a = e.what());
        return 1;
    }
}
