#pragma once
// Building an index from token embeddings.
#include <cstddef>
#include <string>
#include <vector>
#include "mars/version.hpp"

namespace mars {
struct build_options {
    size_t threads = 0;  // 0: every CPU this process may use
    // Two or more directories, one per drive: the index files are striped over them.
    std::vector<std::string> shard_roots;
    // Overrides of the paper's build configuration, as a JSON object, e.g.
    // R"({"partition": {"leaves": 1048576}})". Empty: the defaults, with the partition sized from
    // the corpus.
    std::string config_json;
    // The directory relative paths in config_json are relative to; empty: the current directory.
    std::string config_dir;
    // How the index was made, recorded in its manifest (e.g. the command line).
    std::string provenance = "mars::build";
};

// Builds an index in directory `out` (created if missing; it must not hold an index already) from the token embeddings in
// `embeddings_path` (emb.f16.bin, emb.bin or emb.npy) and the documents' token counts in
// `document_lengths_path`.
MARS_API void build(const std::string& embeddings_path,
                    const std::string& document_lengths_path,
                    const std::string& out,
                    const build_options& options = {});

// The configuration build() would use for these embeddings and options, as JSON: the paper's
// defaults, the overrides, and the partition sized from the corpus.
MARS_API std::string build_configuration(const std::string& embeddings_path,
                                         const std::string& document_lengths_path,
                                         const build_options& options = {});
}  // namespace mars
