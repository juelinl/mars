// storage/bundle.hpp against expected values: the JSON reader, a write/open round trip, layout
// selection (the layouts map's overrides) and refusal of inconsistent bundles (size, hash,
// missing file). Tier files are stubs that carry only the right magic, so serving is not
// exercised here.
#include "storage/bundle.hpp"
#include <fmt/format.h>
#include <unistd.h>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include "config/settings.hpp"
#include "core/doc_format.hpp"
#include "core/json.hpp"
#include "core/print.hpp"
#include "core/rabitq/rotator.hpp"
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

void write(const fs::path& path, const std::string& bytes) {
    std::ofstream(path, std::ios::binary).write(bytes.data(), std::streamsize(bytes.size()));
}

std::string stub(const char* magic, size_t bytes) {
    std::string s(magic);
    s.resize(bytes, 'x');
    return s;
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        // JSON reader.
        auto v =
            json::parse(R"({"a": [1, 2.5, "x\"y", true, null], "b": {"c": 9007199254740992}})");
        check(v.at("a").items.size() == 5 && v.at("a").items[2].str() == "x\"y" &&
                  v.at("b").at("c").u64() == 9007199254740992ull,
              "json values");
        fails([] { json::parse("{\"a\": 1,}"); }, "trailing comma");
        fails([] { json::parse("{\"a\": 1, \"a\": 2}"); }, "duplicate key");
        fails([] { json::parse("[1] x"); }, "trailing characters");
        check(json::quote("a\"b") == "\"a\\\"b\"", "quote");

        const fs::path root =
            fs::temp_directory_path() / ("bundle_test_" + std::to_string(getpid()));
        fs::create_directories(root);
        {
            std::ofstream doclens(root / "doclens.bin", std::ios::binary);
            int32_t count = 3, lens[3] = {40, 0, 60};
            doclens.write(reinterpret_cast<char*>(&count), 4);
            doclens.write(reinterpret_cast<char*>(lens), sizeof(lens));
        }
        write(root / "ivf.bin", stub("CHIVF003", 8192));
        write(root / "flat.bin", stub("CHFLAT03", 4096));
        write(root / "residual4.bin", stub("CHR2R402", 12288));
        write(root / "router.bin", stub("MRSRLI8", 64));
        // A bundle assembled from those files with the writer, as the builders assemble theirs.
        const fs::path out = root / "b.mars";
        {
            storage::bundle_writer w(out.string());
            w.record_hashes(true);
            // rotation.bin: the index header and the rotator.
            doc_format::file_header h;
            h.num_tokens = 100;
            h.dim = 64;
            h.num_leaves = 7;
            h.ex_bits = 3;
            h.padded_dim = 64;
            {
                const std::string path = w.file("rotation.bin");
                std::ofstream rotation(path, std::ios::binary);
                doc_format::write_header(rotation, h, path);
                std::unique_ptr<rabitq::Rotator<float>> rotator(
                    rabitq::choose_rotator<float>(64, h.rotator_type, 64));
                doc_format::save_rotator(rotation, *rotator, path);
            }
            w.add({"rotation.bin", "rotation"});
            w.place((root / "doclens.bin").string(), {"documents.bin", "documents"});
            w.place((root / "router.bin").string(),
                    {"router/leaves.sq8.bin", "router_leaves", "8", "sq8", "router_leaves"});
            w.place((root / "ivf.bin").string(),
                    {"base/ivf/1bit.id-order.bin", "ivf", "1", "id-order", "ivf"});
            w.place((root / "flat.bin").string(),
                    {"base/flat/1bit.32-aligned.bin", "flat", "1", "32-aligned", "flat"});
            w.place((root / "residual4.bin").string(),
                    {"base/residual/4bit.grouped.bin", "residual", "4", "grouped", "residual4"});
            w.publish({h.dim, h.padded_dim, h.num_tokens, 3, h.num_leaves},
                      "{\"tool\": \"bundle_test\"}");
        }
        fails([&] { storage::bundle_writer w(out.string()); }, "refuses to overwrite");
        storage::bundle b(out.string());
        check(b.documents() == 3 && b.tokens() == 100 && b.partitions() == 7 && b.dim() == 64,
              "manifest dimensions");
        check(b.tier_layout("ivf") == "id-order" && b.tier_layout("flat") == "32-aligned" &&
                  b.tier_layout("residual4") == "grouped",
              "served layouts");
        check(fs::path(b.tier_file("ivf")).filename() == "1bit.id-order.bin", "verbose name");
        check(b.tier_file("residual8").empty(), "absent tier");
        storage::verify_bundle(out.string(), true);

        // A second IVF layout added to the manifest, selectable by a layout override.
        fs::copy_file(out / "base/ivf/1bit.id-order.bin", out / "base/ivf/1bit.grouped.bin");
        {
            std::ifstream in_manifest(out / "manifest.json");
            std::string text((std::istreambuf_iterator<char>(in_manifest)), {});
            const std::string file_entry = "\"base/ivf/1bit.id-order.bin\": {";
            const auto at = text.find(file_entry);
            check(at != std::string::npos, "manifest has the ivf entry");
            text.insert(
                at,
                "\"base/ivf/1bit.grouped.bin\": {\"kind\": \"ivf\", \"bits\": \"1\", \"layout\": \"grouped\", "
                "\"page_bytes\": 4096, \"bytes\": 8192},\n    ");
            const std::string tier = "{\"id-order\": \"base/ivf/1bit.id-order.bin\"}";
            const auto t = text.find(tier);
            check(t != std::string::npos, "manifest has the ivf tier");
            text.replace(
                t,
                tier.size(),
                "{\"id-order\": \"base/ivf/1bit.id-order.bin\", \"grouped\": \"base/ivf/1bit.grouped.bin\"}");
            std::ofstream(out / "manifest.json") << text;
        }
        // Layout overrides (tier -> layout).
        check(fs::path(storage::bundle(out.string(), {{"ivf", "grouped"}}).tier_file("ivf"))
                      .filename() == "1bit.grouped.bin",
              "layout override");
        fails([&] { storage::bundle x(out.string(), {{"ivf", "nope"}}); }, "unknown layout");
        fails(
            [&] {
                storage::bundle x(out.string(), {{"residual8", "grouped"}});
            },
            "absent tier override");

        // Inconsistencies are refused.
        fs::resize_file(out / "base/flat/1bit.32-aligned.bin", 8192);
        fails([&] { storage::bundle x(out.string()); }, "size mismatch");
        fs::resize_file(out / "base/flat/1bit.32-aligned.bin", 4096);
        {  // Right size, wrong content: only verify_bundle (hashes) notices.
            std::fstream f(out / "base/flat/1bit.32-aligned.bin",
                           std::ios::in | std::ios::out | std::ios::binary);
            f.seekp(100);
            f.put('z');
        }
        storage::bundle still(out.string());
        fails([&] { storage::verify_bundle(out.string(), true); }, "hash mismatch");
        fs::rename(out / "base/residual/4bit.grouped.bin", root / "moved.bin");
        fails([&] { storage::bundle x(out.string()); }, "missing file");
        fs::remove_all(root);
        mars::print_line("bundle: json, round trip, layouts and consistency checks pass");
    } catch (const std::exception& e) {
        mars::print_stderr("FAIL: {error}", "error"_a = e.what());
        return 1;
    }
}
