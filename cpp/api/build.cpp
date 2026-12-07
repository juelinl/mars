// mars::build (include/mars/build.hpp) over construction::build_onepass.
#include "mars/build.hpp"
#include <filesystem>
#include "api/guard.hpp"
#include "construction/build_config.hpp"
#include "construction/onepass_build.hpp"
#include "construction/raw_reader.hpp"

namespace fs = std::filesystem;

namespace mars {
namespace {
construction::build_config configuration(const std::string& embeddings_path,
                                         const std::string& document_lengths_path,
                                         const build_options& options) {
    auto config = construction::parse_build_config(
        options.config_json.empty() ? "{}" : options.config_json, options.config_dir);
    config.data = fs::absolute(embeddings_path).string();
    config.doclens = fs::absolute(document_lengths_path).string();
    if (options.threads)
        config.threads = options.threads;
    return config;
}
}  // namespace

void build(const std::string& embeddings_path,
           const std::string& document_lengths_path,
           const std::string& out,
           const build_options& options) {
    api::guarded([&] {
        api::require_cpu();
        auto config = configuration(embeddings_path, document_lengths_path, options);
        construction::build_onepass(config, out, options.shard_roots, options.provenance);
    });
}

std::string build_configuration(const std::string& embeddings_path,
                                const std::string& document_lengths_path,
                                const build_options& options) {
    return api::guarded([&] {
        auto config = configuration(embeddings_path, document_lengths_path, options);
        construction::resolve_partition(config, construction::raw_file(config.data).n());
        return construction::to_json(config);
    });
}
}  // namespace mars
