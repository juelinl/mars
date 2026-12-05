// mars_bundle: checks index bundles (storage/bundle.hpp).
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
#include "storage/bundle.hpp"
using mars::storage::bundle;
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
            for (const char* tier : {"router_leaves", "ivf", "flat", "residual_hi", "residual_lo"})
                if (!b.tier_file(tier).empty())
                    mars::print_line("  tier {tier} -> {layout}",
                                     "tier"_a = tier,
                                     "layout"_a = b.tier_layout(tier));
        } else
            throw std::invalid_argument("unknown command " + command);
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
