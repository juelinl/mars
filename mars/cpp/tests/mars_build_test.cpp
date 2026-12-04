// mars_build --onepass (construction/onepass_build.hpp) and mars_build --place
// (construction/bundle_build.hpp) on synthetic clustered embeddings, by exact comparison. The
// default bundle has every tier and an int8 router (no RaBitQ router) that routes; RaBitQ routers
// on request route too and leave every other tier unchanged; a document placement leaves every
// record unchanged; bad configurations are rejected. (The resume and external-partition checks went
// with the two-step mars_build CONFIG OUT build; the one-pass build does not resume.)
#include <fmt/format.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "construction/bundle_build.hpp"
#include "construction/onepass_build.hpp"
#include "core/io.hpp"
#include "core/print.hpp"
#include "exec/team.hpp"
#include "kernels/query_luts.hpp"
#include "search/index.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "search/stages/routing/ivf_router.hpp"
#include "search/stages/routing/rabitq_ivf.hpp"
#include "storage/bundle.hpp"
namespace fs = std::filesystem;
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

template <class F>
void fails(F f, const char* what) {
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

// 3000 tokens around 24 centres in 128 dimensions, documents of 1..40 tokens.
void write_inputs(const fs::path& dir) {
    constexpr int d = 128, centres = 24;
    std::mt19937_64 rng(3);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<int> lens;
    int n = 0;
    while (n < 3000) {
        const int len = std::min(1 + int(rng() % 40), 3000 - n);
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
}

// The one-pass configuration; `extra`: further top-level members, each starting with ", ".
std::string config_text(size_t leaves, const std::string& extra = "") {
    return "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", \"partition\": {\"sample\": 3000, \"holdout\": 200, "
           "\"parents\": 6, \"leaves\": " +
           std::to_string(leaves) + ", \"coarse_points\": 64, \"backend\": \"fp32\"}" + extra + "}";
}

// The leaf representatives (rotated, padded rows) of an export_encoded directory.
std::vector<float> representatives(const fs::path& encoded, size_t leaves) {
    std::vector<float> reps(leaves * 128);
    std::ifstream(encoded / "representatives.f32", std::ios::binary)
        .seekg(std::streamoff(construction::kEncodedHeader))
        .read(reinterpret_cast<char*>(reps.data()), std::streamsize(reps.size() * sizeof(float)));
    return reps;
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        const fs::path dir =
            fs::temp_directory_path() / ("mars_build_test_" + std::to_string(getpid()));
        fs::create_directories(dir);
        write_inputs(dir);
        const auto config = construction::parse_onepass_config(
            config_text(40,
                        ", \"onepass\": {\"export_encoded\": \"enc\", \"orders_out\": \"orders\"}"),
            dir.string());
        const std::string out = (dir / "bundle").string();
        construction::build_onepass(config, out, {}, "mars_build_test");

        const storage::bundle b(out);
        check(b.tokens() == 3000 && b.partitions() == 40 && b.dim() == 128, "bundle shape");
        check(b.tier_layout("router_leaves") == "sq8", "served router layout");
        check(b.tier_file("router").empty() &&
                  !fs::exists(fs::path(out) / "router/rabitq-1+4bit.bin") &&
                  !fs::exists(fs::path(out) / "router/rabitq-1+8bit.bin"),
              "default build wrote RaBitQ routers");
        for (const char* tier : {"router_leaves", "ivf", "flat", "residual8", "ivf_lookup"})
            check(!b.tier_file(tier).empty(), "bundle tier missing");
        check(slurp(fs::path(out) / "manifest.json").find("\"leaves\": 40") != std::string::npos,
              "configuration not recorded");
        storage::verify_bundle(out, true);
        fails([&] { construction::build_onepass(config, out, {}, "again"); },
              "overwrote a finished bundle");

        // The int8 IVF router routes a representative to itself.
        const auto reps = representatives(dir / "enc", 40);
        {
            search::ivf_router router(b.tier_file("router_leaves"));
            check(router.leaves() == 40 && router.clusters() == 6 && router.format() == 2,
                  "router shape");
            std::vector<std::vector<size_t>> routes;
            router.search(exec::team(1), reps.data() + 7 * 128, 1, 1, 6, routes);
            check(routes.size() == 1 && routes[0].size() == 1 && routes[0][0] == 7,
                  "router does not find its own point");
        }

        // RaBitQ routers on request, beside the int8 router, from the same encodings and orders:
        // the 1+8-bit one routes a representative to itself, and every other tier is unchanged.
        {
            const auto routed = construction::parse_onepass_config(
                config_text(
                    40,
                    ", \"encoded_from\": \"enc\", \"router\": {\"bits\": [4, 8], \"serve\": 4}, "
                    "\"onepass\": {\"doc_order\": \"orders/doc.order.u32\", \"ivf_order\": "
                    "\"orders/ivf.order.u32\"}"),
                dir.string());
            const std::string out2 = (dir / "routers").string();
            construction::build_onepass(routed, out2, {}, "mars_build_test");
            const storage::bundle b2(out2);
            check(b2.tier_layout("router") == "rabitq-1+4" &&
                      b2.tier_layout("router_leaves") == "sq8",
                  "RaBitQ router tiers");
            search::rabitq_ivf router((fs::path(out2) / "router/rabitq-1+8bit.bin").string());
            check(router.points() == 40 && router.bits() == 9, "RaBitQ router shape");
            query_object q(const_cast<float*>(reps.data()) + 7 * 128, 128, 1);
            const kernels::query_lut_context luts(&q, 1, 128);
            std::vector<std::vector<size_t>> routes;
            router.search(exec::team(1), reps.data() + 7 * 128, luts, 1, 1, 6, routes);
            check(routes.size() == 1 && routes[0].size() == 1 && routes[0][0] == 7,
                  "RaBitQ router does not find its own point");
            for (const char* tier : {"router_leaves", "ivf", "ivf_lookup", "flat", "residual8"})
                check(slurp(b2.tier_file(tier)) == slurp(b.tier_file(tier)),
                      "RaBitQ routers changed a tier");
            check(slurp(b2.file("rotation.bin")) == slurp(b.file("rotation.bin")),
                  "RaBitQ routers changed the rotation");
        }

        // Placement (mars_build --place): documents in reverse order; every record is unchanged.
        {
            const size_t docs = b.documents();
            std::vector<uint32_t> reversed(docs);
            for (size_t i = 0; i < docs; ++i)
                reversed[i] = uint32_t(docs - 1 - i);
            std::ofstream(dir / "reversed.u32", std::ios::binary)
                .write(reinterpret_cast<const char*>(reversed.data()),
                       std::streamsize(reversed.size() * 4));
            const std::string out3 = (dir / "placed").string();
            construction::place_bundle(out,
                                       (dir / "reversed.u32").string(),
                                       out3,
                                       "mars_build_test",
                                       {"8"},
                                       "8-aligned-nofactor");
            const storage::bundle b3(out3);
            check(b3.tier_layout("flat") == "8-aligned-nofactor-ordered" &&
                      b3.tier_layout("residual8") == "grouped-ordered",
                  "placed layouts");
            mvr_index index(b.file("rotation.bin"), quantized_payload_mode::RoutingOnly);
            index.set_doc_mapping(load_doclens(b.file("documents.bin")));
            const search::flat_store flat(
                b.tier_file("flat"), index, search::flat_store::verify::lean);
            const uint64_t signs = flat.signs_identity();
            {
                search::residual_store x(b.tier_file("residual8"), index, signs);
                search::residual_store y(b3.tier_file("residual8"), index, signs);
                for (size_t doc = 0; doc < docs; ++doc)
                    check(x.read_document(doc) == y.read_document(doc),
                          "placed residual record differs");
            }
            // Flat records through the offset table (page 1 of the file).
            auto flat_record = [&](const std::string& path, size_t doc) {
                const search::flat_store store(path, index, search::flat_store::verify::lean);
                std::ifstream in(path, std::ios::binary);
                uint64_t offset = 0;
                in.seekg(std::streamoff(4096 + doc * 8)).read(reinterpret_cast<char*>(&offset), 8);
                std::string bytes(store.record_bytes(doc), '\0');
                in.seekg(std::streamoff(offset)).read(bytes.data(), std::streamsize(bytes.size()));
                return bytes;
            };
            for (size_t doc = 0; doc < docs; doc += 7)
                check(
                    flat_record(b.tier_file("flat"), doc) == flat_record(b3.tier_file("flat"), doc),
                    "placed flat record differs");
        }

        fails(
            [&] {
                construction::parse_build_config(
                    "{\"data\": \"a\", \"doclens\": \"b\", \"leaf\": 3}");
            },
            "accepted an unknown key");
        fails(
            [&] {
                construction::parse_build_config(
                    "{\"data\": \"a\", \"doclens\": \"b\", \"router\": {\"bits\": [8], \"serve\": 4}}");
            },
            "accepted a served router width that is not built");
        fails(
            [&] {
                construction::parse_build_config(
                    "{\"data\": \"a\", \"doclens\": \"b\", \"router\": {\"bits\": [], \"leaves\": []}}");
            },
            "accepted a configuration without a router");
        fails(
            [&] {
                construction::parse_build_config(
                    "{\"data\": \"a\", \"doclens\": \"b\", \"residual\": {\"bits\": [5]}}");
            },
            "accepted 5-bit residuals");
        fs::remove_all(dir);
        mars::print_line(
            "mars_build: bundle, routing, RaBitQ routers, placement and configuration checks pass");
    } catch (const std::exception& e) {
        mars::print_stderr("FAIL: {error}", "error"_a = e.what());
        return 1;
    }
}
