// mars_build (construction/onepass_build.hpp) on synthetic clustered embeddings. A build
// at the orders another build stored must equal that build file for file and give equivalent
// manifests, with other residual windows and raw chunks, and striped over three roots. Also
// checked: the orders each bundle stores and their names (computed, given, identity). The records
// a document placement leaves unchanged are checked in mars_build_test.
#include <fcntl.h>
#include <fmt/format.h>
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "construction/onepass_build.hpp"
#include "core/json.hpp"
#include "core/print.hpp"
#include "io/striped_file.hpp"
#include "storage/bundle.hpp"
namespace fs = std::filesystem;
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

// A bundle file's logical bytes: the file itself, or its stripes read back in order.
std::string logical(const fs::path& p) {
    if (!io::has_stripes(p.string()))
        return slurp(p);
    io::striped_handle h(p.string(), O_RDONLY);
    std::string out(h.size(), '\0');
    io::pread_striped(h.view(), out.data(), out.size(), 0);
    return out;
}

// Writes raw.bin and doclens.bin: about 6000 tokens around 24 centres in 128 dimensions, in
// documents of 1 to 40 tokens.
void write_inputs(const fs::path& dir) {
    constexpr int d = 128, centres = 24, tokens = 6000;
    std::mt19937_64 rng(3);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<int> lens;
    int n = 0;
    while (n < tokens) {
        const int len = std::min(1 + int(rng() % 40), tokens - n);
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

// Every file of bundle `a` except the manifest, stripe sidecars, build scratch and the stored
// orders (named after where they came from) has the same logical bytes in `b`, and the manifests
// list the same files (kind, bits, layout, bytes, crc32c) and tiers.
void same_bundles(const fs::path& a, const fs::path& b) {
    size_t files = 0;
    for (const auto& e : fs::recursive_directory_iterator(a)) {
        if (!e.is_regular_file())
            continue;
        const std::string rel = fs::relative(e.path(), a).string();
        if (rel == "manifest.json" || rel.ends_with(".stripes") || rel.rfind(".build", 0) == 0 ||
            rel.rfind("orders/", 0) == 0)
            continue;
        check(logical(b / rel) == slurp(e.path()), "file differs: " + rel);
        ++files;
    }
    const auto ma = json::parse(slurp(a / "manifest.json")),
               mb = json::parse(slurp(b / "manifest.json"));
    for (const char* key : {"format", "dim", "padded_dim", "tokens", "documents", "partitions"})
        check(ma.at(key).type == mb.at(key).type && ma.at(key).number == mb.at(key).number &&
                  ma.at(key).text == mb.at(key).text,
              std::string("manifest field differs: ") + key);
    auto tier_files = [](const json::value& m) {
        size_t n = 0;
        for (const auto& [path, f] : m.at("files").fields)
            n += path.rfind("orders/", 0) != 0;
        return n;
    };
    check(tier_files(ma) == tier_files(mb), "manifests list different files");
    for (const auto& [path, f] : ma.at("files").fields) {
        if (path.rfind("orders/", 0) == 0)
            continue;
        const auto& g = mb.at("files").at(path);
        for (const char* key : {"kind", "bits", "layout", "crc32c"})
            check(f.has(key) == g.has(key) && (!f.has(key) || f.at(key).str() == g.at(key).str()),
                  "manifest entry differs: " + path + " " + key);
        check(f.at("bytes").u64() == g.at("bytes").u64(), "manifest bytes differ: " + path);
    }
    check(ma.at("tiers").fields.size() == mb.at("tiers").fields.size(),
          "manifests list different tiers");
    for (const auto& [tier, t] : ma.at("tiers").fields) {
        const auto& u = mb.at("tiers").at(tier);
        check(t.at("serve").str() == u.at("serve").str(), "served layout differs: " + tier);
        for (const auto& [layout, path] : t.at("layouts").fields)
            check(u.at("layouts").at(layout).str() == path.str(), "tier layout differs: " + tier);
    }
    // The manifests also list files and tiers in the same order: the text between "files" and
    // "build", without the orders' lines.
    auto core = [](const std::string& m) {
        std::istringstream lines(
            m.substr(m.find("\"files\""), m.find("\"build\"") - m.find("\"files\"")));
        std::string out;
        for (std::string line; std::getline(lines, line);)
            if (line.find("\"orders/") == std::string::npos)
                out += line + "\n";
        return out;
    };
    check(core(slurp(a / "manifest.json")) == core(slurp(b / "manifest.json")),
          "manifest file / tier order differs");
    check(files >= 6, "too few files compared");
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        const fs::path dir =
            fs::temp_directory_path() / ("onepass_test_" + std::to_string(getpid()));
        fs::create_directories(dir);
        write_inputs(dir);
        auto config = [&](const std::string& extra) {
            return construction::parse_build_config(
                "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", \"partition\": {\"sample\": "
                "6000, \"holdout\": 300, \"parents\": 6, \"leaves\": 40, \"coarse_points\": 64, "
                "\"backend\": \"fp32\"}, \"threads\": 4, \"stripe_unit\": 8192" +
                    extra + "}",
                dir.string());
        };
        // 1. A build from raw, with small residual windows: many windows per tier and documents
        //    across window edges. It stores the orders it computed (named chain) as files of no
        //    tier, and the manifest names them.
        auto own = config("");
        check(own.hkm.coarse_rescore == 8 && own.hkm.leaves == 40, "configuration defaults");
        own.residual_window = 16384;
        construction::build_onepass(own, (dir / "own").string(), {}, "onepass_test own");
        {
            const storage::bundle b((dir / "own").string());
            size_t orders = 0;
            for (const auto& f : b.files())
                if (f.path.rfind("orders/", 0) == 0) {
                    check((f.kind == "doc_order" || f.kind == "ivf_order") && f.layout == "chain" &&
                              !f.hash.empty(),
                          "stored order entry");
                    ++orders;
                }
            check(orders == 2, "two stored orders");
            check(slurp(dir / "own/manifest.json")
                          .find("\"orders\": {\"doc\": \"orders/doc.chain.u32\"") !=
                      std::string::npos,
                  "manifest names the orders used");
            check(b.tier_layout("ivf") == "leaf-ordered-aligned-nofactor" &&
                      b.tier_layout("flat") == "8-aligned-nofactor-ordered" &&
                      b.tier_layout("residual_hi") == "grouped-ordered" &&
                      b.tier_layout("residual_lo") == "grouped-ordered",
                  "tier layouts");
            check(!fs::exists(dir / "own/spill"), "spill left behind");
            storage::verify_bundle((dir / "own").string(), true);
        }
        // 2. A build at the orders stored in the first bundle, with the default residual window,
        //    reproduces it file for file; an order from a bundle keeps its name.
        auto given = config(
            ", \"doc_order\": \"own/orders/doc.chain.u32\", \"ivf_order\": "
            "\"own/orders/ivf.chain.u32\"");
        construction::build_onepass(given, (dir / "given").string(), {}, "onepass_test given");
        same_bundles(dir / "own", dir / "given");
        check(
            slurp(dir / "given/orders/doc.chain.u32") == slurp(dir / "own/orders/doc.chain.u32") &&
                slurp(dir / "given/orders/ivf.chain.u32") ==
                    slurp(dir / "own/orders/ivf.chain.u32"),
            "an order from a bundle keeps its name");
        // 3. The same build striped over three roots.
        std::vector<std::string> roots;
        for (int s = 0; s < 3; ++s)
            roots.push_back((dir / ("drive" + std::to_string(s))).string());
        construction::build_onepass(
            given, (dir / "striped").string(), roots, "onepass_test striped");
        same_bundles(dir / "own", dir / "striped");
        check(
            io::has_stripes((dir / "striped/base/residual/8bit-hi.grouped-ordered.bin").string()) &&
                fs::exists(dir / "drive2/striped/base/residual/8bit-lo.grouped-ordered.bin"),
            "tier not striped");
        check(!fs::exists(dir / "striped/spill") && !fs::exists(dir / "drive0/striped/spill"),
              "spill left behind");
        // 4. Identity orders are named identity.
        auto identity = [&](const fs::path& like, const fs::path& path) {
            std::vector<uint32_t> order(fs::file_size(like) / sizeof(uint32_t));
            for (size_t i = 0; i < order.size(); ++i)
                order[i] = uint32_t(i);
            std::ofstream(path, std::ios::binary)
                .write(reinterpret_cast<const char*>(order.data()),
                       std::streamsize(order.size() * sizeof(uint32_t)));
        };
        identity(dir / "own/orders/doc.chain.u32", dir / "doc.u32");
        identity(dir / "own/orders/ivf.chain.u32", dir / "ivf.u32");
        construction::build_onepass(
            config(", \"doc_order\": \"doc.u32\", \"ivf_order\": \"ivf.u32\""),
            (dir / "unplaced").string(),
            {},
            "onepass_test unplaced");
        check(fs::exists(dir / "unplaced/orders/doc.identity.u32") &&
                  fs::exists(dir / "unplaced/orders/ivf.identity.u32"),
              "identity orders");
        check(slurp(storage::bundle((dir / "unplaced").string()).tier_file("flat")) !=
                  slurp(storage::bundle((dir / "own").string()).tier_file("flat")),
              "the id-order flat tier equals the placed one");
        fs::remove_all(dir);
        mars::print_line(
            "onepass: a build at its own orders reproduces it, plain and striped; orders named");
        return 0;
    } catch (const std::exception& e) {
        mars::print_stderr("onepass_test: {error}", "error"_a = e.what());
        return 1;
    }
}
