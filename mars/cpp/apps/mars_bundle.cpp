// mars_bundle: checks and extends index bundles (storage/bundle.hpp).
//
//   mars_bundle verify BUNDLE [--require-hashes]
//   mars_bundle info BUNDLE
//   mars_bundle planes BUNDLE [--shard-root DIR ...] [--stripe-unit BYTES]
//   mars_bundle add-order BUNDLE doc|ivf NAME FILE
//
// Bundles are built by mars_build --onepass. verify recomputes the recorded hashes; info prints
// the files and the served tiers. planes adds the 8-bit residual tier's high and low planes for
// progressive reranking (tiers residual_hi and residual_lo; residual_plane_stream, residual_plane_images in
// search/stages/rerank/residual_store.hpp) to a published bundle. With --shard-root, one
// per drive as mars_build --onepass takes them, each plane file is striped over the drives in
// units of --stripe-unit bytes (default 524288). add-order stores FILE, a uint32 permutation of the
// documents (doc: file position -> document id) or of the IVF leaves (ivf), in the published
// bundle as orders/doc.NAME.u32 or orders/ivf.NAME.u32 (storage/bundle.hpp), for building its
// placement variants (mars_build --place, onepass.doc_order / onepass.ivf_order).
#include <fmt/format.h>
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/io.hpp"
#include "core/print.hpp"
#include "io/striped_file.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "storage/bundle.hpp"
using mars::storage::bundle;
using namespace fmt::literals;

int main(int argc, char** argv) {
    try {
        if (argc < 3)
            throw std::invalid_argument(
                "usage: mars_bundle verify BUNDLE [--require-hashes] "
                "| info BUNDLE | planes BUNDLE [--shard-root DIR ...] [--stripe-unit BYTES] "
                "| add-order BUNDLE doc|ivf NAME FILE");
        const std::string command = argv[1], target = argv[2];
        if (command == "verify") {
            const bool require = argc > 3 && std::string(argv[3]) == "--require-hashes";
            mars::storage::verify_bundle(target, require);
            mars::print_line("verified {bundle}", "bundle"_a = target);
        } else if (command == "info") {
            const bundle b(target);
            mars::print_line(
                "bundle {id}: dim {dim}, {documents} documents, {tokens} tokens, "
                "{partitions} partitions",
                "id"_a = b.id(),
                "dim"_a = b.dim(),
                "documents"_a = b.documents(),
                "tokens"_a = b.tokens(),
                "partitions"_a = b.partitions());
            for (const auto& f : b.files())
                mars::print_line("  {path}  kind={kind}{bits}{layout} bytes={bytes}{hash}",
                                 "path"_a = f.path,
                                 "kind"_a = f.kind,
                                 "bits"_a = f.bits.empty() ? "" : " bits=" + f.bits,
                                 "layout"_a = f.layout.empty() ? "" : " layout=" + f.layout,
                                 "bytes"_a = f.bytes,
                                 "hash"_a = f.hash.empty() ? "" : " crc32c=" + f.hash);
            for (const char* tier : {"router_leaves",
                                     "router",
                                     "ivf",
                                     "flat",
                                     "residual4",
                                     "residual8",
                                     "residual_hi",
                                     "residual_lo",
                                     "ivf_lookup"})
                if (!b.tier_file(tier).empty())
                    mars::print_line("  tier {tier} -> {layout}",
                                     "tier"_a = tier,
                                     "layout"_a = b.tier_layout(tier));
        } else if (command == "planes") {
            std::vector<std::string> roots;
            uint64_t unit = 524288;
            for (int i = 3; i < argc; ++i) {
                const std::string flag = argv[i];
                if (i + 1 >= argc)
                    throw std::invalid_argument(flag + " needs a value");
                if (flag == "--shard-root")
                    roots.push_back(argv[++i]);
                else if (flag == "--stripe-unit")
                    unit = std::stoull(argv[++i]);
                else
                    throw std::invalid_argument("unknown flag " + flag);
            }
            const bundle b(target);
            const std::string source = b.tier_file("residual8");
            if (source.empty())
                throw std::invalid_argument("planes: the bundle has no residual8 tier");
            // Each plane is streamed window by window (residual_plane_stream), as mars_build --onepass
            // writes its residual tiers, so memory stays near one window however large the residual
            // file (the in-memory version needed about 1.8 x the 8-bit file: 152 GB on MS MARCO).
            const auto doclens = mars::load_doclens(b.file("documents.bin"));
            const std::pair<const char*, bool> planes[] = {{"hi", true}, {"lo", false}};
            for (const auto& [name, high] : planes) {
                const std::string relative =
                    std::string("base/residual/8bit-") + name + ".grouped-ordered.bin";
                std::vector<std::string> shards;
                for (const auto& root : roots)
                    shards.push_back(mars::io::shard_path(root, target, relative));
                std::filesystem::create_directories(
                    std::filesystem::path(b.file(relative)).parent_path());
                mars::io::striped_writer writer(b.file(relative), shards, unit);
                const uint64_t granule = writer.piece() * std::max<size_t>(1, shards.size());
                const uint64_t window =
                    std::max<uint64_t>(1, (uint64_t(1) << 30) / granule) * granule;
                uint32_t crc = 0;
                uint64_t emitted = 0;
                auto emit = [&](uint64_t offset, const uint8_t* data, uint64_t bytes) {
                    auto part = std::async(std::launch::async, [data, bytes] {
                        return mars::storage::crc32c_bytes(data, bytes, 16);
                    });
                    writer.write(offset, data, bytes);
                    const uint32_t c32 = part.get();
                    crc = emitted ? mars::storage::crc32c_combine(crc, c32, bytes) : c32;
                    emitted += bytes;
                };
                const uint64_t bytes =
                    mars::search::residual_plane_stream(source, doclens, high, window, emit);
                const double seconds = writer.finish();
                const std::pair<uint64_t, uint32_t> known{bytes, crc};
                mars::storage::add_to_bundle(
                    target,
                    {relative, "residual", "4", "grouped-ordered", std::string("residual_") + name},
                    &known);
                mars::print_line(
                    "planes: {file} {bytes} bytes, {shards} shards, written in {seconds:g} s",
                    "file"_a = relative,
                    "bytes"_a = bytes,
                    "shards"_a = shards.size(),
                    "seconds"_a = seconds);
            }
        } else if (command == "add-order") {
            if (argc != 6)
                throw std::invalid_argument(
                    "usage: mars_bundle add-order BUNDLE doc|ivf NAME FILE");
            const std::string what = argv[3], name = argv[4], file = argv[5];
            std::ifstream in(file, std::ios::binary);
            if (!in)
                throw std::invalid_argument("cannot open " + file);
            const auto bytes = std::filesystem::file_size(file);
            if (bytes % sizeof(uint32_t))
                throw std::invalid_argument(file + " is not a uint32 array");
            std::vector<uint32_t> order(bytes / sizeof(uint32_t));
            in.read(reinterpret_cast<char*>(order.data()), std::streamsize(bytes));
            if (!in)
                throw std::runtime_error("cannot read " + file);
            mars::storage::add_order(target, what, name, order);
            mars::print_line("add-order: {path} ({entries} entries)",
                             "path"_a = mars::storage::order_path(what, name),
                             "entries"_a = order.size());
        } else
            throw std::invalid_argument("unknown command " + command);
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
