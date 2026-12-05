// mars_build: builds an index from raw token embeddings.
//
//   mars_build DATA DOCLENS OUT [--threads N] [--config FILE] [--shard-root DIR ...]
//              [--print-config]
//
// DATA: the token embeddings (emb.f16.bin, emb.bin or emb.npy; .agents/data.md), DOCLENS: the
// documents' token counts, OUT: the index directory to create. The build uses the paper's
// configuration (construction/build_config.hpp), with the partition sized from the corpus as the
// paper sized it; --config FILE overrides any of its keys with a JSON object (e.g.
// {"partition": {"leaves": 1048576}}). With two or more --shard-root DIR, one per drive, the tier files are
// striped over the drives (DIR/<OUT name>/..., described by OUT/<file>.stripes); without, they are
// plain files in OUT. --print-config prints the effective configuration and exits.
#include <fmt/format.h>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "construction/build_config.hpp"
#include "construction/onepass_build.hpp"
#include "construction/raw_reader.hpp"
#include "core/print.hpp"
namespace fs = std::filesystem;
using namespace mars;
using namespace fmt::literals;

namespace {
constexpr const char* kUsage =
    "usage: mars_build DATA DOCLENS OUT [--threads N] [--config FILE] [--shard-root DIR ...] "
    "[--print-config]";
}

int main(int argc, char** argv) try {
    set_log_sink(print_log);
    std::vector<std::string> positional, roots;
    std::string config_file;
    size_t threads = 0;
    bool print_config = false;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto value = [&]() -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument(arg + " needs a value");
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            print_line("{usage}", "usage"_a = kUsage);
            return 0;
        } else if (arg == "--threads") {
            const std::string v = value();
            size_t used = 0;
            threads = std::stoul(v, &used);
            if (used != v.size() || !threads)
                throw std::invalid_argument("--threads needs a positive count");
        } else if (arg == "--config")
            config_file = value();
        else if (arg == "--shard-root")
            roots.push_back(value());
        else if (arg == "--print-config")
            print_config = true;
        else if (arg.rfind("--", 0) == 0)
            throw std::invalid_argument("unknown option " + arg + " (" + kUsage + ")");
        else
            positional.push_back(arg);
    }
    if (positional.size() != 3 && !(print_config && positional.size() >= 2))
        throw std::invalid_argument(kUsage);
    // The configuration: the defaults, the file's overrides, then the command line.
    std::string text = "{}", base_dir;
    if (!config_file.empty()) {
        std::ifstream in(config_file);
        if (!in)
            throw std::invalid_argument("cannot open " + config_file);
        std::ostringstream all;
        all << in.rdbuf();
        text = all.str();
        base_dir = fs::absolute(config_file).parent_path().string();
    }
    auto config = construction::parse_build_config(text, base_dir);
    config.data = fs::absolute(positional[0]).string();
    config.doclens = fs::absolute(positional[1]).string();
    if (threads)
        config.threads = threads;
    if (print_config) {
        construction::resolve_partition(config, construction::raw_file(config.data).n());
        print_line("{config}", "config"_a = construction::to_json(config));
        return 0;
    }
    // The command line, recorded in the manifest as provenance.
    std::string command;
    for (int i = 0; i < argc; ++i)
        command += (i ? " " : "") + std::string(argv[i]);
    construction::build_onepass(config, positional[2], roots, command);
    return 0;
} catch (const std::exception& e) {
    print_stderr("mars_build: {error}", "error"_a = e.what());
    return 1;
}
