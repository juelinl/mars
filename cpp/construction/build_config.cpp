// mars_build's configuration (build_config.hpp): parsing and the manifest's JSON.
#include "construction/build_config.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <initializer_list>
#include <stdexcept>
#include "core/json.hpp"
namespace fs = std::filesystem;
using namespace fmt::literals;

namespace mars::construction {
namespace {
void check_keys(const json::value& object,
                std::initializer_list<const char*> keys,
                const std::string& where) {
    if (object.type != json::value::kind::kObject)
        throw std::invalid_argument(where + " must be a JSON object");
    // A plain reference, not a structured binding: clang 18 cannot capture a binding in a lambda
    // when OpenMP is on (clang 23 can).
    for (const auto& field : object.fields) {
        const std::string& key = field.first;
        if (std::none_of(keys.begin(), keys.end(), [&](const char* k) { return key == k; }))
            throw std::invalid_argument("unknown configuration key " + where + "." + key);
    }
}

void read(const json::value& object, const char* key, uint64_t& out) {  // size_t too
    if (object.has(key))
        out = object.at(key).u64();
}

void read(const json::value& object, const char* key, bool& out) {
    if (!object.has(key))
        return;
    if (object.at(key).type != json::value::kind::kBoolean)
        throw std::invalid_argument(std::string(key) + " must be a boolean");
    out = object.at(key).flag;
}

nearest_backend backend_named(const std::string& name) {
    if (name == "auto")
        return kernels::nearest::best_available();
    for (auto b : {nearest_backend::kAmx, nearest_backend::kAvx512Bf16, nearest_backend::kFp32})
        if (name == kernels::nearest::name(b))
            return b;
    throw std::invalid_argument("partition.backend must be auto, amx-bf16, avx512-bf16 or fp32");
}
}  // namespace

namespace {
// The power of two nearest to x (geometrically), at least 1.
size_t nearest_pow2(double x) {
    if (x <= 1)
        return 1;
    return size_t(1) << size_t(std::lround(std::log2(x)));
}
}  // namespace

void resolve_partition(build_config& config, size_t tokens) {
    if (!config.hkm.leaves)
        config.hkm.leaves =
            std::max(nearest_pow2(double(tokens) / 1000),
                     std::min<size_t>(size_t(1) << 19, nearest_pow2(double(tokens) / 512)));
    if (!config.hkm.parents)
        config.hkm.parents = std::max<size_t>(
            1, std::max(std::min<size_t>(4096, config.hkm.leaves / 128), config.hkm.leaves / 1024));
    if (!config.sample)
        config.sample =
            config.hkm.leaves * 15625 / 256;  // 32,000,000 / 2^19 = 15,625 / 2^8 rows per leaf
}

build_config parse_build_config(const std::string& text, const std::string& base_dir) {
    const auto root = json::parse(text);
    check_keys(root,
               {"data",
                "doclens",
                "rotation",
                "partition",
                "doc_order",
                "ivf_order",
                "stripe_unit",
                "hash",
                "threads"},
               "config");
    build_config config;
    auto resolve = [&](const std::string& value) {
        const fs::path path = value;
        return (path.is_relative() && !base_dir.empty() ? fs::path(base_dir) / path : path)
            .string();
    };
    if (root.has("data"))
        config.data = resolve(root.at("data").str());
    if (root.has("doclens"))
        config.doclens = resolve(root.at("doclens").str());
    if (root.has("rotation")) {
        const auto& rotation_json = root.at("rotation");
        check_keys(rotation_json, {"seed"}, "rotation");
        read(rotation_json, "seed", config.rotation_seed);
    }
    if (root.has("partition")) {
        const auto& partition_json = root.at("partition");
        check_keys(partition_json,
                   {"sample",
                    "holdout",
                    "parents",
                    "leaves",
                    "coarse_points",
                    "coarse_iters",
                    "leaf_iters",
                    "probes",
                    "seed",
                    "backend",
                    "coarse_rescore"},
                   "partition");
        read(partition_json, "sample", config.sample);
        read(partition_json, "holdout", config.holdout);
        read(partition_json, "parents", config.hkm.parents);
        read(partition_json, "leaves", config.hkm.leaves);
        read(partition_json, "coarse_points", config.hkm.coarse_points);
        read(partition_json, "coarse_iters", config.hkm.coarse_iters);
        read(partition_json, "leaf_iters", config.hkm.leaf_iters);
        read(partition_json, "probes", config.hkm.probes);
        read(partition_json, "seed", config.hkm.seed);
        read(partition_json, "coarse_rescore", config.hkm.coarse_rescore);
        if (partition_json.has("backend"))
            config.hkm.kind = backend_named(partition_json.at("backend").str());
    }
    if (root.has("doc_order"))
        config.doc_order = resolve(root.at("doc_order").str());
    if (root.has("ivf_order"))
        config.ivf_order = resolve(root.at("ivf_order").str());
    read(root, "stripe_unit", config.stripe_unit);
    read(root, "hash", config.hash);
    read(root, "threads", config.threads);
    if (!config.stripe_unit || config.stripe_unit % 4096)
        throw std::invalid_argument("stripe_unit: a multiple of 4096");
    if (!kernels::nearest::available(config.hkm.kind))
        throw std::invalid_argument(std::string(kernels::nearest::name(config.hkm.kind)) +
                                    " is unavailable on this CPU");
    return config;
}

std::string to_json(const build_config& config) {
    auto member = [](const char* name, const std::string& value) {
        return value.empty() ? std::string()
                             : fmt::format(" \"{name}\": {value},\n",
                                           "name"_a = name,
                                           "value"_a = json::quote(value));
    };
    return fmt::format(
        "{{\"data\": {data},\n"
        " \"doclens\": {doclens},\n"
        " \"rotation\": {{\"seed\": {rotation_seed}}},\n"
        " \"partition\": {{\"sample\": {sample}, \"holdout\": {holdout}, "
        "\"parents\": {parents}, \"leaves\": {leaves}, \"coarse_points\": {coarse_points}, "
        "\"coarse_iters\": {coarse_iters}, \"leaf_iters\": {leaf_iters}, "
        "\"probes\": {probes}, \"seed\": {seed}, \"backend\": {backend}, "
        "\"coarse_rescore\": {coarse_rescore}}},\n"
        "{doc_order}{ivf_order}"
        " \"stripe_unit\": {stripe_unit}, \"hash\": {hash}, \"threads\": {threads}}}",
        "data"_a = json::quote(config.data),
        "doclens"_a = json::quote(config.doclens),
        "rotation_seed"_a = config.rotation_seed,
        "sample"_a = config.sample,
        "holdout"_a = config.holdout,
        "parents"_a = config.hkm.parents,
        "leaves"_a = config.hkm.leaves,
        "coarse_points"_a = config.hkm.coarse_points,
        "coarse_iters"_a = config.hkm.coarse_iters,
        "leaf_iters"_a = config.hkm.leaf_iters,
        "probes"_a = config.hkm.probes,
        "seed"_a = config.hkm.seed,
        "backend"_a = json::quote(kernels::nearest::name(config.hkm.kind)),
        "coarse_rescore"_a = config.hkm.coarse_rescore,
        "doc_order"_a = member("doc_order", config.doc_order),
        "ivf_order"_a = member("ivf_order", config.ivf_order),
        "stripe_unit"_a = config.stripe_unit,
        "hash"_a = config.hash ? "true" : "false",
        "threads"_a = config.threads);
}
}  // namespace mars::construction
