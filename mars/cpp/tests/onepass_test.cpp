// mars_build --onepass (construction/onepass_build.hpp) on synthetic clustered embeddings. A build
// in document and IVF id order (identity orders), placed by place_bundle (mars_build --place) at
// the orders a one-pass build computed, must equal that build file for file and give equivalent
// manifests: the one-pass layout of each tier in its final order against place_bundle's relayout of
// the records. The same must hold for a one-pass build from the exported encodings striped over
// three roots at the orders stored in the first bundle, and for builds that spill the residual
// records to disk, striped and as one file. Also checked: the orders each bundle stores (computed,
// identity, given, carried and applied by place_bundle, added with storage::add_order) and a
// build without the ivf_lookup tier. (Until 2026-11 the reference was the two-step pipeline,
// build_bundle then place_bundle; the two-step build was removed, and place_bundle of an id-order
// one-pass build replaces it.)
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
#include "construction/bundle_build.hpp"
#include "construction/ivf_lookup_build.hpp"  // ivf_lookup_path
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
    check(files >= 8, "too few files compared");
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
        const std::string partition =
            "\"partition\": {\"sample\": 6000, \"holdout\": 300, \"parents\": 6, \"leaves\": 40, \"coarse_points\": "
            "64, "
            "\"backend\": \"fp32\"}, \"router\": {\"bits\": [4, 8], \"serve\": 4}, \"threads\": 4";
        // 1. One-pass build from raw, exporting its encodings and its document and IVF orders.
        const auto own = construction::parse_onepass_config(
            "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", " + partition +
                ", \"onepass\": {\"export_encoded\": \"enc\", \"export_partition\": \"part\", \"orders_out\": \"orders\", "
                "\"stripe_unit\": 8192, "
                "\"knn\": {\"kernel\": \"auto\"}}}",
            dir.string());
        check(
            own.build.hkm.coarse_rescore == 8 && own.build.residual_bits == std::vector<size_t>{8},
            "onepass defaults");
        construction::build_onepass(own, (dir / "own").string(), {}, "onepass_test own");
        // The bundle stores the orders it computed (named chain), the same as orders_out's copy,
        // as files of no tier.
        {
            const storage::bundle b((dir / "own").string());
            check(
                slurp(dir / "own/orders/doc.chain.u32") == slurp(dir / "orders/doc.order.u32") &&
                    slurp(dir / "own/orders/ivf.chain.u32") == slurp(dir / "orders/ivf.order.u32"),
                "stored orders differ from orders_out");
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
        }
        // 2. One-pass build from the exported encodings in id order, then place_bundle at the
        //    exported orders.
        auto identity = [&](const fs::path& like, const fs::path& path) {
            std::vector<uint32_t> order(fs::file_size(like) / sizeof(uint32_t));
            for (size_t i = 0; i < order.size(); ++i)
                order[i] = uint32_t(i);
            std::ofstream(path, std::ios::binary)
                .write(reinterpret_cast<const char*>(order.data()),
                       std::streamsize(order.size() * sizeof(uint32_t)));
        };
        identity(dir / "orders/doc.order.u32", dir / "doc.identity.u32");
        identity(dir / "orders/ivf.order.u32", dir / "ivf.identity.u32");
        const auto unplaced = construction::parse_onepass_config(
            "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", " + partition +
                ", \"encoded_from\": \"enc\", \"onepass\": {\"doc_order\": \"doc.identity.u32\", "
                "\"ivf_order\": \"ivf.identity.u32\"}}",
            dir.string());
        construction::build_onepass(
            unplaced, (dir / "unplaced").string(), {}, "onepass_test unplaced");
        check(slurp(storage::bundle((dir / "unplaced").string()).tier_file("flat")) !=
                  slurp(storage::bundle((dir / "own").string()).tier_file("flat")),
              "the id-order flat tier equals the placed one");
        // export_partition writes the partition files of export_encoded and nothing else; a build from it
        // re-encodes from the raw rows (with the residual spill) and equals the build from the full export.
        for (const char* f : {"labels.u32", "leaf_parent.u32", "representatives.f32", "coarse.f32"})
            check(slurp(dir / "part" / f) == slurp(dir / "enc" / f),
                  std::string("export_partition ") + f);
        check(!fs::exists(dir / "part/codes.u8") && !fs::exists(dir / "part/residual8.rec"),
              "partition only");
        const auto from_partition = construction::parse_onepass_config(
            "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", " + partition +
                ", \"encoded_from\": \"part\", \"onepass\": {\"doc_order\": \"doc.identity.u32\", "
                "\"ivf_order\": \"ivf.identity.u32\"}}",
            dir.string());
        construction::build_onepass(
            from_partition, (dir / "unplaced-part").string(), {}, "onepass_test from partition");
        same_bundles(dir / "unplaced-part", dir / "unplaced");
        construction::place_bundle((dir / "unplaced").string(),
                                   (dir / "orders/doc.order.u32").string(),
                                   (dir / "placed").string(),
                                   "onepass_test place",
                                   {"8"},
                                   "8-aligned-nofactor",
                                   (dir / "orders/ivf.order.u32").string(),
                                   "aligned-nofactor");
        same_bundles(dir / "placed", dir / "own");
        // The id-order build stores identity orders; place_bundle carries them over and adds the
        // orders it applied, named after their files (doc.order.u32: order).
        check(fs::exists(dir / "unplaced/orders/doc.identity.u32") &&
                  fs::exists(dir / "unplaced/orders/ivf.identity.u32"),
              "identity orders");
        for (const char* f : {"orders/doc.identity.u32", "orders/ivf.identity.u32"})
            check(slurp(dir / "placed" / f) == slurp(dir / "unplaced" / f), "carried order");
        check(slurp(dir / "placed/orders/doc.order.u32") == slurp(dir / "orders/doc.order.u32") &&
                  slurp(dir / "placed/orders/ivf.order.u32") == slurp(dir / "orders/ivf.order.u32"),
              "applied orders stored");
        storage::verify_bundle((dir / "placed").string(), true);
        // 3. One-pass build from the export and the orders stored in the first bundle, striped over
        //    three roots.
        const auto given = construction::parse_onepass_config(
            "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", " + partition +
                ", \"encoded_from\": \"enc\", \"onepass\": {\"doc_order\": \"own/orders/doc.chain.u32\", "
                "\"ivf_order\": \"own/orders/ivf.chain.u32\", \"stripe_unit\": 8192}}",
            dir.string());
        std::vector<std::string> roots;
        for (int s = 0; s < 3; ++s)
            roots.push_back((dir / ("drive" + std::to_string(s))).string());
        construction::build_onepass(
            given, (dir / "striped").string(), roots, "onepass_test striped");
        same_bundles(dir / "placed", dir / "striped");
        check(
            slurp(dir / "striped/orders/doc.chain.u32") == slurp(dir / "own/orders/doc.chain.u32"),
            "an order from a bundle keeps its name");
        check(io::has_stripes((dir / "striped/base/residual/8bit.grouped-ordered.bin").string()) &&
                  fs::exists(dir / "drive2/striped/base/residual/8bit.grouped-ordered.bin"),
              "tier not striped");
        // 4. One-pass build from raw at the same orders with the residual records spilled (the
        //    default), striped and as one file. Small residual windows put many windows in each
        //    tier and documents across window edges.
        for (const bool striped : {true, false}) {
            const auto spilled = construction::parse_onepass_config(
                "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", " + partition +
                    ", \"onepass\": {\"doc_order\": \"orders/doc.order.u32\", \"ivf_order\": "
                    "\"orders/ivf.order.u32\", \"stripe_unit\": 8192, \"residual_window\": 16384}}",
                dir.string());
            check(spilled.residual_source == "spill", "residual_source defaults to spill");
            const std::string name = striped ? "spilled" : "spilled1";
            std::vector<std::string> spill_roots;
            if (striped)
                for (int s = 0; s < 3; ++s)
                    spill_roots.push_back((dir / ("drive" + std::to_string(s))).string());
            construction::build_onepass(
                spilled, (dir / name).string(), spill_roots, "onepass_test spilled");
            same_bundles(dir / "placed", dir / name);
            check(!fs::exists(dir / name / "spill") && !fs::exists(dir / "drive0" / name / "spill"),
                  "spill left behind");
            check(slurp(dir / name / "manifest.json").find("\"residual_spilled\": true") !=
                      std::string::npos,
                  "residual not spilled");
            check(slurp(dir / name / "manifest.json").find("\"sample_spilled\": true") !=
                      std::string::npos,
                  "sample not spilled");
        }
        // 5. onepass.ivf_lookup false: no ivf_lookup tier, every other tier as before.
        {
            const auto lean = construction::parse_onepass_config(
                "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", " + partition +
                    ", \"encoded_from\": \"enc\", \"onepass\": {\"doc_order\": \"orders/doc.order.u32\", "
                    "\"ivf_order\": \"orders/ivf.order.u32\", \"ivf_lookup\": false}}",
                dir.string());
            check(!lean.ivf_lookup && own.ivf_lookup, "onepass.ivf_lookup");
            const fs::path out = dir / "lean";
            construction::build_onepass(lean, out.string(), {}, "onepass_test lean");
            const storage::bundle a(out.string()), b((dir / "own").string());
            check(a.tier_file("ivf_lookup").empty() &&
                      !fs::exists(out / construction::ivf_lookup_path),
                  "ivf_lookup written although disabled");
            for (const char* tier : {"ivf", "flat", "residual8", "router_leaves"})
                check(slurp(a.tier_file(tier)) == slurp(b.tier_file(tier)),
                      std::string("tier differs without ivf_lookup: ") + tier);
            check(a.files().size() + 1 == b.files().size(), "file count without ivf_lookup");
            bool rejected = false;
            try {
                construction::parse_onepass_config(
                    "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", \"onepass\": {\"ivf_lookup\": 1}}");
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected, "onepass.ivf_lookup must be a boolean");
        }
        // 6. Orders added to a published bundle (mars_bundle add-order): recorded, hashed and
        //    verified; wrong lengths, non-permutations, taken names, bad names and kinds refused.
        {
            const std::string b = (dir / "own").string();
            const storage::bundle before(b);
            std::vector<uint32_t> reversed(before.documents());
            for (size_t i = 0; i < reversed.size(); ++i)
                reversed[i] = uint32_t(reversed.size() - 1 - i);
            storage::add_order(b, "doc", "reversed", reversed);
            const storage::bundle after(b);
            bool listed = false;
            for (const auto& f : after.files())
                listed = listed || (f.path == "orders/doc.reversed.u32" && f.kind == "doc_order" &&
                                    f.layout == "reversed" && !f.hash.empty());
            check(listed && after.files().size() == before.files().size() + 1 &&
                      after.tier_file("flat") == before.tier_file("flat"),
                  "added order");
            storage::verify_bundle(b, true);
            auto refused = [&](const std::string& what,
                               const std::string& name,
                               const std::vector<uint32_t>& order) {
                bool threw = false;
                try {
                    storage::add_order(b, what, name, order);
                } catch (const std::invalid_argument&) {
                    threw = true;
                }
                check(threw, "add_order accepted " + what + " " + name);
            };
            std::vector<uint32_t> short_order(reversed.begin(), reversed.end() - 1),
                repeated = reversed;
            repeated[0] = repeated[1];
            refused("doc", "short", short_order);
            refused("doc", "repeated", repeated);
            refused("doc", "reversed", reversed);
            refused("doc", "a.b", reversed);
            refused("leaf", "x", reversed);
            refused("ivf", "docs", reversed);
            check(!fs::exists(dir / "own/orders/doc.short.u32") &&
                      storage::bundle(b).files().size() == after.files().size(),
                  "refused orders left behind");
        }
        storage::bundle opened((dir / "striped").string());
        check(!opened.tier_file("flat").empty() &&
                  opened.tier_layout("ivf") == "leaf-ordered-aligned-nofactor",
              "striped bundle tiers");
        fs::remove_all(dir);
        mars::print_line(
            "onepass: own build == id-order build placed at its orders; striped and spilled builds "
            "equal");
        return 0;
    } catch (const std::exception& e) {
        mars::print_stderr("onepass_test: {error}", "error"_a = e.what());
        return 1;
    }
}
