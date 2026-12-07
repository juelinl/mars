// search/stages/routing/ivf_router.hpp, the int8 IVF router, on synthetic clustered leaves. The
// leaf score kernels (AMX, VNNI, scalar) must agree exactly. Routes and distances must equal a
// reference computed with the same arithmetic, for every coarse back end, worker count and leaf
// kernel, and recall the exact FP32 nearest leaves. Malformed tiers must be rejected, and a built
// bundle must serve end to end (and be refused without its router tier).
#include "search/stages/routing/ivf_router.hpp"
#include <fmt/format.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "construction/onepass_build.hpp"
#include "core/io.hpp"
#include "core/print.hpp"
#include "core/query.hpp"
#include "exec/team.hpp"
#include "kernels/routing/leaf_int8.hpp"
#include "search/search.hpp"
#include "search/searcher.hpp"
#include "search/stages/routing/ivf_router_builder.hpp"
#include "storage/bundle.hpp"
#include "tests/test_team.hpp"
namespace fs = std::filesystem;
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}

template <class F>
void fails(F f, const std::string& what) {
    bool threw = false;
    try {
        f();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, what);
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

void spill(const fs::path& p, const std::string& bytes) {
    std::ofstream(p, std::ios::binary).write(bytes.data(), std::streamsize(bytes.size()));
}
namespace leaf = kernels::leaf_int8;

// The int8 leaf score kernels agree exactly. Dimension 128 exercises AMX's resident path and 192
// its step loop.
void leaf_kernels_agree() {
    std::mt19937_64 rng(3);
    for (size_t dim : {size_t(128), size_t(192)}) {
        const size_t blocks = 3;
        leaf::query_rows q;
        q.resize(dim, 32);
        for (size_t i = 0; i < 32 * dim; ++i) {
            q.s8[i] = int8_t(int(rng() % 255) - 127);
            q.u8[i] = uint8_t(int(q.s8[i]) + 128);
        }
        aligned_vector_64<int8_t> leaves(blocks * leaf::block_bytes(dim));
        std::vector<int32_t> sums(blocks * 16, 0);
        for (size_t b = 0; b < blocks; ++b)
            for (size_t l = 0; l < 16; ++l)
                for (size_t d = 0; d < dim; ++d) {
                    const int8_t v = int8_t(int(rng() % 255) - 127);
                    leaves[b * leaf::block_bytes(dim) + (d / 4) * 64 + l * 4 + d % 4] = v;
                    sums[b * 16 + l] += v;
                }
        for (uint32_t mask : {0xffffffffu, 0x00010003u, 0x80000000u}) {
            std::vector<int32_t> want(blocks * 512), got(blocks * 512);
            leaf::scores(
                leaf::kernel::kScalar, q, leaves.data(), sums.data(), blocks, mask, want.data());
            for (size_t b = 0; b < blocks; ++b)  // the reference itself, against a direct sum
                for (size_t l = 0; l < 16; ++l) {
                    int32_t s = 0;
                    const size_t t = size_t(31 - __builtin_clz(mask));
                    for (size_t d = 0; d < dim; ++d)
                        s += q.s8[t * dim + d] *
                             leaves[b * leaf::block_bytes(dim) + (d / 4) * 64 + l * 4 + d % 4];
                    check(want[(b * 32 + t) * 16 + l] == s, "scalar leaf scores");
                }
            for (auto k : {leaf::kernel::kVnni, leaf::kernel::kAmx}) {
                if (!leaf::available(k)) {
                    mars::print_line("leaf kernel {kernel} not available: not tested",
                                     "kernel"_a = leaf::name(k));
                    continue;
                }
                leaf::scores(k, q, leaves.data(), sums.data(), blocks, mask, got.data());
                for (size_t b = 0; b < blocks; ++b)
                    for (size_t t = 0; t < 32; ++t)
                        if (mask >> t & 1)
                            for (size_t l = 0; l < 16; ++l)
                                check(got[(b * 32 + t) * 16 + l] == want[(b * 32 + t) * 16 + l],
                                      "leaf kernel scores differ from the scalar reference");
            }
        }
    }
}

// Clustered leaves around `clusters` centres, each labelled by its nearest centre.
struct synthetic {
    size_t n, clusters, dim;
    std::vector<float> coarse, points;
    std::vector<uint32_t> labels;

    synthetic(size_t n_, size_t clusters_, size_t dim_, uint64_t seed)
        : n(n_), clusters(clusters_), dim(dim_) {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> normal(0.f, 1.f);
        coarse.resize(clusters * dim);
        points.resize(n * dim);
        labels.resize(n);
        for (auto& x : coarse)
            x = normal(rng);
        for (size_t i = 0; i < n; ++i) {
            const size_t c = rng() % clusters;
            for (size_t j = 0; j < dim; ++j)
                points[i * dim + j] = coarse[c * dim + j] + 0.5f * normal(rng);
            float best = std::numeric_limits<float>::max();
            for (size_t c2 = 0; c2 < clusters; ++c2) {
                float d = 0;
                for (size_t j = 0; j < dim; ++j)
                    d += (points[i * dim + j] - coarse[c2 * dim + j]) *
                         (points[i * dim + j] - coarse[c2 * dim + j]);
                if (d < best)
                    best = d, labels[i] = uint32_t(c2);
            }
        }
    }

    // `tokens` query rows: leaves plus small noise, every eighth row unrelated Gaussian noise.
    std::vector<float> queries(size_t tokens, uint64_t seed) const {
        std::mt19937_64 rng(seed);
        std::normal_distribution<float> normal(0.f, 1.f), noise(0.f, 0.05f);
        std::vector<float> q(tokens * dim);
        for (size_t t = 0; t < tokens; ++t) {
            const size_t p = rng() % n;
            for (size_t j = 0; j < dim; ++j)
                q[t * dim + j] = t % 8 == 7 ? 2 * normal(rng) : points[p * dim + j] + noise(rng);
        }
        return q;
    }
};

// A router tier, parsed (the file layout of ivf_router_builder.hpp).
struct tier {
    uint64_t n = 0, dim = 0, clusters = 0;
    std::vector<float> centroids, scale, norm2, coarse_dot;
    std::vector<uint64_t> sizes,
        first;  // first: per coarse cluster, the grouped index of its first leaf (+ total)
    std::vector<uint32_t> ids;
    std::vector<int8_t> codes;

    explicit tier(const std::string& path) {
        const std::string bytes = slurp(path);
        check(bytes.compare(0, 8, std::string(search::kIvfRouterMagic, 8)) == 0, "tier magic");
        size_t at = 8;
        auto take = [&](void* out, size_t count) {
            check(at + count <= bytes.size(), "tier truncated");
            std::memcpy(out, bytes.data() + at, count);
            at += count;
        };
        take(&n, 8);
        take(&dim, 8);
        take(&clusters, 8);
        centroids.resize(clusters * dim);
        take(centroids.data(), centroids.size() * 4);
        sizes.resize(clusters);
        take(sizes.data(), clusters * 8);
        ids.resize(n);
        take(ids.data(), n * 4);
        for (auto* v : {&scale, &norm2, &coarse_dot}) {
            v->resize(n);
            take(v->data(), n * 4);
        }
        codes.resize(n * dim);
        take(codes.data(), codes.size());
        check(at == bytes.size(), "tier size");
        first.assign(clusters + 1, 0);
        for (size_t c = 0; c < clusters; ++c)
            first[c + 1] = first[c] + sizes[c];
    }
};

// The reference: the router's arithmetic, one token and leaf at a time. It takes the router's own
// coarse picks, the int8 query, exact int32 dot products and the router's float formula, and
// returns per token the k nearest leaves by (distance, id), farthest first, with their distances.
void reference(const search::ivf_router& router,
               const tier& t,
               const float* rows,
               size_t num_query_tokens,
               size_t k,
               size_t probes,
               std::vector<std::vector<size_t>>& routes,
               std::vector<std::vector<float>>& distances) {
    const size_t dim = t.dim;
    probes = std::min(probes, size_t(t.clusters));
    std::vector<search::ivf_coarse::pick> picks;
    search::router_profile unused;
    router.coarse_layer().select(exec::team(1),
                                 rows,
                                 num_query_tokens,
                                 probes,
                                 search::ivf_coarse::distance::kSquared,
                                 picks,
                                 unused);
    routes.assign(num_query_tokens, {});
    distances.assign(num_query_tokens, {});
    std::vector<int8_t> q8(dim);
    for (size_t q = 0; q < num_query_tokens; ++q) {
        const float* row = rows + q * dim;
        float top = 0;
        for (size_t d = 0; d < dim; ++d)
            top = std::max(top, std::fabs(row[d]));
        const float qscale = top / 127.0f, inv = top > 0 ? 127.0f / top : 0.0f;
        for (size_t d = 0; d < dim; ++d)
            q8[d] = int8_t(std::clamp(std::nearbyint(row[d] * inv), -127.0f, 127.0f));
        std::vector<std::pair<float, uint32_t>> all;
        for (size_t r = 0; r < probes; ++r) {
            const auto& pick = picks[q * probes + r];
            for (size_t j = t.first[pick.id]; j < t.first[pick.id + 1]; ++j) {
                int32_t dot = 0;
                for (size_t d = 0; d < dim; ++d)
                    dot += int32_t(q8[d]) * int32_t(t.codes[j * dim + d]);
                const float add = t.norm2[j] + 2 * t.coarse_dot[j];
                all.push_back(
                    {std::fma((-2.0f * qscale) * t.scale[j], float(dot), pick.distance + add),
                     t.ids[j]});
            }
        }
        const size_t keep = std::min(k, all.size());
        std::partial_sort(all.begin(), all.begin() + keep, all.end());
        for (size_t j = keep; j > 0; --j) {
            routes[q].push_back(all[j - 1].second);
            distances[q].push_back(all[j - 1].first);
        }
    }
}

// Routes against the reference for every coarse back end available here, two worker counts and
// every leaf kernel.
void routes_exact(const synthetic& s, const std::string& path) {
    const tier t(path);
    search::ivf_router router(path, mars::test::loading_team());
    check(router.leaves() == s.n && router.clusters() == s.clusters &&
              router.dimension() == s.dim && router.bytes() >= s.n * s.dim,
          "router shape");
    const auto queries = s.queries(32, 21);
    using backend = search::ivf_coarse::backend;
    size_t compared = 0;
    for (auto b : {backend::kFp32, backend::kAvx512Bf16, backend::kAmxBf16}) {
        try {
            search::ivf_coarse::named(search::ivf_coarse::name(b));
        } catch (const std::invalid_argument&) {
            mars::print_line("router coarse {coarse} not available: not tested",
                             "coarse"_a = search::ivf_coarse::name(b));
            continue;
        }
        router.set_coarse(b);
        for (size_t probes : {size_t(1), size_t(3), size_t(8), s.clusters})
            for (size_t num_query_tokens :
                 {size_t(1), size_t(13), size_t(16), size_t(17), size_t(32)})
                for (size_t k : {size_t(1), size_t(16), size_t(100)}) {
                    std::vector<std::vector<size_t>> want, got;
                    std::vector<std::vector<float>> want_d, got_d;
                    reference(router, t, queries.data(), num_query_tokens, k, probes, want, want_d);
                    router.set_leaf_kernel(leaf::kernel::kScalar);
                    for (size_t workers : {size_t(1), size_t(4)}) {
                        router.search(exec::team(workers),
                                      queries.data(),
                                      num_query_tokens,
                                      k,
                                      probes,
                                      got,
                                      nullptr,
                                      &got_d);
                        check(got == want && got_d == want_d,
                              std::string("int8 routes differ from the exact reference (coarse ") +
                                  search::ivf_coarse::name(b) + ")");
                    }
                    for (auto kern : {leaf::kernel::kVnni, leaf::kernel::kAmx}) {
                        if (!leaf::available(kern))
                            continue;
                        router.set_leaf_kernel(kern);
                        router.search(exec::team(3),
                                      queries.data(),
                                      num_query_tokens,
                                      k,
                                      probes,
                                      got,
                                      nullptr,
                                      &got_d);
                        check(got == want && got_d == want_d,
                              "int8 routes depend on the score kernel");
                    }
                    for (const auto& r : want)
                        compared += r.size();
                }
    }
    router.set_coarse(backend::kFp32);
    mars::print_line("ivf router (dim {dim}): {compared} route entries equal the exact reference",
                     "dim"_a = s.dim,
                     "compared"_a = compared);
}

// Every coarse cluster probed: the routes recall the exact FP32 nearest leaves, and the bf16 coarse back
// ends pick nearly the same routes as fp32.
void routes_recall(const synthetic& s, const std::string& path) {
    search::ivf_router router(path, mars::test::loading_team());
    constexpr size_t k = 16, tokens = 32;
    const auto queries = s.queries(tokens, 5);
    std::vector<std::vector<size_t>> all;
    router.search(exec::team(2), queries.data(), tokens, k, s.clusters, all);
    size_t hits = 0;
    for (size_t q = 0; q < tokens; ++q) {
        check(all[q].size() == k, "int8 route length");
        std::vector<std::pair<float, size_t>> exact(s.n);
        for (size_t p = 0; p < s.n; ++p) {
            float d = 0;
            for (size_t j = 0; j < s.dim; ++j) {
                const float x = queries[q * s.dim + j] - s.points[p * s.dim + j];
                d += x * x;
            }
            exact[p] = {d, p};
        }
        std::partial_sort(exact.begin(), exact.begin() + k, exact.end());
        std::set<size_t> truth;
        for (size_t j = 0; j < k; ++j)
            truth.insert(exact[j].second);
        for (size_t id : all[q])
            hits += truth.count(id);
    }
    const double recall = double(hits) / double(tokens * k);
    mars::print_line("ivf router: recall@16 vs exact routes {recall:.3f}", "recall"_a = recall);
    check(recall > 0.95, "int8 router recall");
    using backend = search::ivf_coarse::backend;
    for (auto b : {backend::kAvx512Bf16, backend::kAmxBf16}) {
        try {
            search::ivf_coarse::named(search::ivf_coarse::name(b));
        } catch (const std::invalid_argument&) {
            continue;
        }
        std::vector<std::vector<size_t>> fp32, bf16;
        router.set_coarse(backend::kFp32);
        router.search(exec::team(1), queries.data(), tokens, k, 4, fp32);
        router.set_coarse(b);
        router.search(exec::team(1), queries.data(), tokens, k, 4, bf16);
        size_t same = 0;
        for (size_t q = 0; q < tokens; ++q) {
            std::set<size_t> a(fp32[q].begin(), fp32[q].end());
            for (size_t id : bf16[q])
                same += a.count(id);
        }
        mars::print_line("router coarse {coarse}: {fraction:.3f} of fp32's routes",
                         "coarse"_a = search::ivf_coarse::name(b),
                         "fraction"_a = double(same) / double(tokens * k));
        check(double(same) >= 0.98 * double(tokens * k), "bf16 coarse routes");
    }
}

// The loader rejects malformed tiers.
void malformed_tiers(const synthetic& s, const std::string& v2, const std::string& dir) {
    const std::string bytes = slurp(v2), bad = dir + "-bad.bin";
    spill(bad, bytes.substr(0, bytes.size() - 1));
    fails([&] { search::ivf_router r(bad, mars::test::loading_team()); },
          "loaded a truncated tier");
    spill(bad, "XXXXXXXX" + bytes.substr(8));
    fails([&] { search::ivf_router r(bad, mars::test::loading_team()); },
          "loaded a tier without the magic");
    {  // a repeated leaf id
        std::string dup = bytes;
        const size_t ids_at = 32 + s.clusters * s.dim * 4 + s.clusters * 8;
        std::memcpy(dup.data() + ids_at + 4, dup.data() + ids_at, 4);
        spill(bad, dup);
        fails([&] { search::ivf_router r(bad, mars::test::loading_team()); },
              "loaded a tier with a repeated leaf id");
    }
    std::remove(bad.c_str());
}

// Writes raw.bin and doclens.bin: 4000 tokens around 16 centres in 128 dimensions, documents of
// 1..70 tokens.
std::vector<float> write_inputs(const fs::path& dir) {
    constexpr int d = 128, centres = 16;
    std::mt19937_64 rng(5);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<int> lens;
    int n = 0;
    while (n < 4000) {
        const int len = std::min(1 + int(rng() % 70), 4000 - n);
        lens.push_back(len);
        n += len;
    }
    std::vector<float> centre(centres * d), data(size_t(n) * d);
    for (auto& x : centre)
        x = normal(rng);
    for (int t = 0; t < n; ++t) {
        const int c = int(rng() % centres);
        for (int j = 0; j < d; ++j)
            data[size_t(t) * d + j] = centre[c * d + j] + 0.3f * normal(rng);
    }
    std::ofstream raw(dir / "raw.bin", std::ios::binary);
    raw.write(reinterpret_cast<const char*>(&n), 4).write(reinterpret_cast<const char*>(&d), 4);
    raw.write(reinterpret_cast<const char*>(data.data()),
              std::streamsize(data.size() * sizeof(float)));
    std::ofstream doclens(dir / "doclens.bin", std::ios::binary);
    const int docs = int(lens.size());
    doclens.write(reinterpret_cast<const char*>(&docs), 4);
    doclens.write(reinterpret_cast<const char*>(lens.data()),
                  std::streamsize(lens.size() * sizeof(int)));
    return data;
}

// Copies `source` into `out` (files linked), keeping the files `keep` accepts; `extra` may write
// further files through the new bundle's writer.
void reassemble(const std::string& source,
                const std::string& out,
                const std::function<bool(const storage::bundle_file&)>& keep,
                const std::function<void(storage::bundle_writer&)>& extra = {}) {
    const storage::bundle src(source);
    storage::bundle_writer w(out);
    w.record_hashes(true);
    for (const auto& f : src.files()) {
        if (!keep(f))
            continue;
        // Files of no tier: the rotation, the documents and the stored orders.
        if (f.kind == "rotation" || f.kind == "documents" || f.kind.ends_with("_order")) {
            w.place(src.file(f.path), {f.path, f.kind, f.bits, f.layout});
            continue;
        }
        // The residual files are the two planes (base/residual/8bit-{hi,lo}.<layout>.bin).
        const std::string tier = f.kind != "residual"                           ? f.kind
                                 : f.path.find("8bit-hi.") != std::string::npos ? "residual_hi"
                                                                                : "residual_lo";
        w.place(src.file(f.path), {f.path, f.kind, f.bits, f.layout, tier});
    }
    if (extra)
        extra(w);
    w.publish({src.dim(), src.dim(), src.tokens(), src.documents(), src.partitions()},
              "{\"tool\": \"ivf_router_test\"}");
}

std::vector<std::vector<size_t>> serve(const std::string& bundle,
                                       const std::vector<std::vector<float>>& queries) {
    const auto inputs = search::resolve_bundle(bundle);
    search::engine_config config;
    config.router_probes = 4;
    const search::searcher s(inputs.inputs, config, mars::test::loading_team());
    search::query_settings settings;
    settings.k = 10;
    settings.nprobe = 6;
    settings.k_doc = 60;
    settings.shortlist = 20;
    const exec::team team(4);
    std::vector<std::vector<size_t>> out;
    for (const auto& q : queries) {
        out.push_back(s.search(team, q.data(), 32, settings));
        check(out.back().size() == 10, "search returns k ids");
    }
    return out;
}

// A bundle built by mars_build serves end to end, the same ids from a copy of it, and
// a copy without its router tier is refused.
void bundles(const fs::path& dir) {
    const auto data = write_inputs(dir);
    const auto config = construction::parse_build_config(
        "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", \"partition\": {\"sample\": 4000, \"holdout\": 200, "
        "\"parents\": 6, \"leaves\": 60, \"coarse_points\": 64, \"backend\": \"fp32\"}}",
        dir.string());
    const std::string built = (dir / "built").string();
    construction::build_onepass(config, built, {}, "ivf_router_test");
    check(storage::bundle(built).tier_layout("router_leaves") == "sq8", "router tier");
    const std::string copy = (dir / "copy").string(), unrouted = (dir / "unrouted").string();
    reassemble(built, copy, [](const storage::bundle_file&) { return true; });
    reassemble(
        built, unrouted, [](const storage::bundle_file& f) { return f.kind != "router_leaves"; });
    for (const auto& b : {copy, unrouted})
        storage::verify_bundle(b, true);

    std::mt19937 rng(17);
    std::vector<std::vector<float>> queries;
    for (size_t q = 0; q < 6; ++q) {
        std::vector<float> query(32 * 128);
        for (size_t t = 0; t < 32; ++t)
            std::copy_n(data.begin() + (rng() % 4000) * 128, 128, query.begin() + t * 128);
        queries.push_back(std::move(query));
    }
    check(serve(copy, queries) == serve(built, queries), "the copied bundle's ids differ");
    fails([&] { serve(unrouted, queries); }, "served a bundle without the router_leaves tier");
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        const fs::path dir =
            fs::temp_directory_path() / ("ivf_router_test_" + std::to_string(getpid()));
        fs::create_directories(dir);
        leaf_kernels_agree();
        {
            const synthetic s(6000, 64, 128, 9);
            const std::string path = (dir / "router.bin").string();
            search::build_ivf_router(
                path, s.points.data(), s.n, s.dim, s.coarse.data(), s.clusters, s.labels.data());
            routes_exact(s, path);
            routes_recall(s, path);
            malformed_tiers(s, path, (dir / "malformed").string());
        }
        {
            const synthetic s(1500, 16, 192, 4);
            const std::string path = (dir / "router192.bin").string();
            search::build_ivf_router(
                path, s.points.data(), s.n, s.dim, s.coarse.data(), s.clusters, s.labels.data());
            routes_exact(s, path);
        }
        bundles(dir);
        fs::remove_all(dir);
        mars::print_line("ivf_router: kernels, exact routes, malformed tiers and bundles pass");
        return 0;
    } catch (const std::exception& e) {
        mars::print_stderr("FAIL: {error}", "error"_a = e.what());
        return 1;
    }
}
