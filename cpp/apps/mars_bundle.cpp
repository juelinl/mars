// mars_bundle: checks index bundles. It uses the public API only (mars/inspect.hpp).
//
//   mars_bundle verify BUNDLE [--require-hashes]
//   mars_bundle info BUNDLE
//
// Bundles are built by mars_build. verify recomputes the recorded hashes; info prints
// the files and the served tiers.
#include <fmt/format.h>
#include <stdexcept>
#include <string>
#include "core/print.hpp"
#include "mars/mars.hpp"
using namespace fmt::literals;

int main(int argc, char** argv) {
    mars::set_log_sink(mars::print_log);
    try {
        if (argc < 3)
            throw std::invalid_argument(
                "usage: mars_bundle verify BUNDLE [--require-hashes] "
                "| info BUNDLE");
        const std::string command = argv[1], target = argv[2];
        if (command == "verify") {
            const bool require = argc > 3 && std::string(argv[3]) == "--require-hashes";
            mars::verify_index(target, require);
            mars::print_line("verified {bundle}", "bundle"_a = target);
        } else if (command == "info") {
            const auto contents = mars::describe_index(target);
            mars::print_line(
                "bundle {id}: dim {dim}, {documents} documents, {tokens} tokens, "
                "{partitions} partitions",
                "id"_a = contents.id,
                "dim"_a = contents.dim,
                "documents"_a = contents.num_documents,
                "tokens"_a = contents.num_tokens,
                "partitions"_a = contents.num_leaves);
            for (const auto& f : contents.files)
                mars::print_line("  {path}  kind={kind}{bits}{layout} bytes={bytes}{hash}",
                                 "path"_a = f.path,
                                 "kind"_a = f.kind,
                                 "bits"_a = f.bits.empty() ? "" : " bits=" + f.bits,
                                 "layout"_a = f.layout.empty() ? "" : " layout=" + f.layout,
                                 "bytes"_a = f.bytes,
                                 "hash"_a = f.crc32c.empty() ? "" : " crc32c=" + f.crc32c);
            for (const auto& [tier, layout] : contents.tiers)
                mars::print_line("  tier {tier} -> {layout}", "tier"_a = tier, "layout"_a = layout);
        } else
            throw std::invalid_argument("unknown command " + command);
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
