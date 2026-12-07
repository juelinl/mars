// mars_build (construction/onepass_build.hpp) on synthetic clustered embeddings, by exact
// comparison. The default bundle has every tier and the int8 router; a build at another document
// order (reversed) leaves every document's flat and residual record unchanged; bad configurations
// and orders are rejected.
#include <fmt/format.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "construction/build_config.hpp"
#include "construction/onepass_build.hpp"
#include "core/io.hpp"
#include "core/print.hpp"
#include "search/one_bit_index.hpp"
#include "search/rotation.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "search/stages/routing/ivf_router.hpp"
#include "storage/bundle.hpp"
#include "tests/test_team.hpp"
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

// The build configuration; `extra`: further top-level members, each starting with ", ".
std::string config_text(const std::string& extra = "") {
    return "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", \"partition\": {\"sample\": "
           "3000, \"holdout\": 200, \"parents\": 6, \"leaves\": 40, \"coarse_points\": 64, "
           "\"backend\": \"fp32\"}" +
           extra + "}";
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
        const auto config = construction::parse_build_config(config_text(), dir.string());
        const std::string out = (dir / "bundle").string();
        construction::build_onepass(config, out, {}, "mars_build_test");

        const storage::bundle b(out);
        check(b.tokens() == 3000 && b.partitions() == 40 && b.dim() == 128, "bundle shape");
        check(b.tier_layout("router_leaves") == "sq8", "served router layout");
        for (const char* tier : {"router_leaves", "ivf", "flat", "residual_hi", "residual_lo"})
            check(!b.tier_file(tier).empty(), "bundle tier missing");
        check(slurp(fs::path(out) / "manifest.json").find("\"leaves\": 40") != std::string::npos,
              "configuration not recorded");
        storage::verify_bundle(out, true);
        fails([&] { construction::build_onepass(config, out, {}, "again"); },
              "overwrote a finished bundle");

        {
            search::ivf_router router(b.tier_file("router_leaves"), mars::test::loading_team());
            check(router.leaves() == 40 && router.clusters() == 6, "router shape");
        }

        // A build at the reversed document order (and the first build's IVF order): every
        // document's records are unchanged.
        {
            const size_t docs = b.documents();
            std::vector<uint32_t> reversed(docs);
            for (size_t i = 0; i < docs; ++i)
                reversed[i] = uint32_t(docs - 1 - i);
            std::ofstream(dir / "reversed.u32", std::ios::binary)
                .write(reinterpret_cast<const char*>(reversed.data()),
                       std::streamsize(reversed.size() * 4));
            const std::string out3 = (dir / "placed").string();
            construction::build_onepass(
                construction::parse_build_config(
                    config_text(", \"doc_order\": \"reversed.u32\", \"ivf_order\": "
                                "\"bundle/orders/ivf.chain.u32\""),
                    dir.string()),
                out3,
                {},
                "mars_build_test reversed");
            const storage::bundle b3(out3);
            check(b3.tier_layout("flat") == "8-aligned-nofactor-ordered" &&
                      b3.tier_layout("residual_hi") == "grouped-ordered" &&
                      b3.tier_layout("residual_lo") == "grouped-ordered",
                  "placed layouts");
            check(slurp(b3.file("orders/doc.reversed.u32")) == slurp(dir / "reversed.u32"),
                  "given order stored under its file's name");
            check(slurp(b3.tier_file("ivf")) == slurp(b.tier_file("ivf")) &&
                      slurp(b3.tier_file("router_leaves")) == slurp(b.tier_file("router_leaves")),
                  "the IVF and router do not depend on the document order");
            auto rotation_file = load_rotation_file(b.file("rotation.bin"));
            rotation_file.shape.set_document_lengths(load_doclens(b.file("documents.bin")));
            const tier_source source{rotation_file.shape, rotation_file.rotation};
            const search::flat_store flat(b.tier_file("flat"),
                                          source,
                                          mars::test::loading_team(),
                                          search::flat_store::verify::kLean);
            const uint64_t signs = flat.signs_identity();
            for (const char* plane : {"residual_hi", "residual_lo"}) {
                search::residual_store x(
                    b.tier_file(plane), source, signs, mars::test::loading_team());
                search::residual_store y(
                    b3.tier_file(plane), source, signs, mars::test::loading_team());
                for (size_t doc = 0; doc < docs; ++doc)
                    check(x.read_document(doc) == y.read_document(doc),
                          "placed residual record differs");
            }
            // Flat records through the offset table (page 1 of the file).
            auto flat_record = [&](const std::string& path, size_t doc) {
                const search::flat_store store(
                    path, source, mars::test::loading_team(), search::flat_store::verify::kLean);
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
                    "{\"data\": \"a\", \"doclens\": \"b\", \"router\": {\"bits\": [4]}}");
            },
            "accepted the removed router section");
        fails(
            [&] {
                construction::parse_build_config(
                    "{\"data\": \"a\", \"doclens\": \"b\", \"onepass\": {}}");
            },
            "accepted the removed onepass section");
        fails(
            [&] {
                construction::parse_build_config(
                    "{\"data\": \"a\", \"doclens\": \"b\", \"stripe_unit\": 1000}");
            },
            "accepted a stripe unit that is not a page multiple");
        // An order that is not a permutation of the documents.
        {
            std::vector<uint32_t> repeated(b.documents(), 0);
            std::ofstream(dir / "repeated.u32", std::ios::binary)
                .write(reinterpret_cast<const char*>(repeated.data()),
                       std::streamsize(repeated.size() * 4));
            fails(
                [&] {
                    construction::build_onepass(
                        construction::parse_build_config(
                            config_text(", \"doc_order\": \"repeated.u32\""), dir.string()),
                        (dir / "bad").string(),
                        {},
                        "mars_build_test bad order");
                },
                "accepted an order that is not a permutation");
        }
        fs::remove_all(dir);
        mars::print_line("mars_build: bundle, router, placement and configuration checks pass");
    } catch (const std::exception& e) {
        mars::print_stderr("FAIL: {error}", "error"_a = e.what());
        return 1;
    }
}
