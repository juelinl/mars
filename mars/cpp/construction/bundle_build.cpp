#include "construction/bundle_build.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include "core/io.hpp"
#include "core/json.hpp"
#include "search/index.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "storage/bundle.hpp"
namespace fs = std::filesystem;
using namespace fmt::literals;

namespace mars::construction {
namespace {
template <class T>
std::vector<T> read_vector(const fs::path& path) {
    std::vector<T> v(fs::file_size(path) / sizeof(T));
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
    if (!in)
        throw std::runtime_error("cannot read " + path.string());
    return v;
}
}  // namespace

// --- encoded_from arrays (format in bundle_build.hpp) ----------------------
json::value encoded_meta(const std::string& path_text,
                         const std::string& kind,
                         size_t rows,
                         size_t row_bytes,
                         uint64_t seed) {
    const fs::path path = path_text;
    std::ifstream in(path, std::ios::binary);
    std::vector<char> page(kEncodedHeader);
    in.read(page.data(), std::streamsize(page.size()));
    uint32_t version = 0, length = 0;
    std::memcpy(&version, page.data() + 8, 4);
    std::memcpy(&length, page.data() + 12, 4);
    if (!in || std::memcmp(page.data(), "CHMRDATA", 8) || version != 1 ||
        16 + size_t(length) > kEncodedHeader)
        throw std::invalid_argument(path.string() + ": not a chimera-encoded/1 file");
    auto meta = json::parse(std::string(page.data() + 16, length));
    const size_t got_rows = meta.at("rows").u64(), got_bytes = meta.at("row_bytes").u64();
    if (meta.at("format").str() != "chimera-encoded/1" || meta.at("kind").str() != kind ||
        (rows && got_rows != rows) || got_bytes != row_bytes ||
        meta.at("rotation_seed").u64() != seed ||
        fs::file_size(path) != kEncodedHeader + got_rows * got_bytes)
        throw std::invalid_argument(path.string() + ": metadata does not match (" + kind + ")");
    return meta;
}

void write_encoded_header(const std::string& path,
                          const std::string& kind,
                          size_t rows,
                          size_t row_bytes,
                          const std::string& dtype,
                          uint64_t seed,
                          const std::string& extra) {
    const std::string meta =
        "{\"format\": \"chimera-encoded/1\", \"kind\": " + json::quote(kind) +
        ", \"rows\": " + std::to_string(rows) + ", \"row_bytes\": " + std::to_string(row_bytes) +
        ", \"dtype\": " + json::quote(dtype) +
        ", \"basis\": \"rotated\", \"rotation_seed\": " + std::to_string(seed) + extra + "}";
    if (16 + meta.size() > kEncodedHeader)
        throw std::invalid_argument("encoded header too long");
    std::vector<char> page(kEncodedHeader, 0);
    std::memcpy(page.data(), "CHMRDATA", 8);
    const uint32_t version = 1, length = uint32_t(meta.size());
    std::memcpy(page.data() + 8, &version, 4);
    std::memcpy(page.data() + 12, &length, 4);
    std::memcpy(page.data() + 16, meta.data(), meta.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(page.data(), std::streamsize(page.size()));
    if (!out)
        throw std::runtime_error("cannot write " + path);
}

namespace {
// --- configuration ---------------------------------------------------------
void check_keys(const json::value& v,
                std::initializer_list<const char*> keys,
                const std::string& where) {
    if (v.type != json::value::kind::object)
        throw std::invalid_argument(where + " must be a JSON object");
    for (const auto& [key, _] : v.fields)
        if (std::none_of(keys.begin(), keys.end(), [&](const char* k) { return key == k; }))
            throw std::invalid_argument("unknown configuration key " + where + "." + key);
}

void read(const json::value& v, const char* key, uint64_t& out) {  // size_t too
    if (v.has(key))
        out = v.at(key).u64();
}

void read(const json::value& v, const char* key, bool& out) {
    if (!v.has(key))
        return;
    if (v.at(key).type != json::value::kind::boolean)
        throw std::invalid_argument(std::string(key) + " must be a boolean");
    out = v.at(key).flag;
}

void read(const json::value& v, const char* key, std::vector<size_t>& out) {
    if (!v.has(key))
        return;
    out.clear();
    for (const auto& item : v.at(key).items)
        out.push_back(size_t(item.u64()));
}

nearest_backend backend_named(const std::string& name) {
    if (name == "auto")
        return kernels::nearest::best_available();
    for (auto b : {nearest_backend::amx, nearest_backend::avx512_bf16, nearest_backend::fp32})
        if (name == kernels::nearest::name(b))
            return b;
    throw std::invalid_argument("partition.backend must be auto, amx-bf16, avx512-bf16 or fp32");
}

std::string list_json(const std::vector<size_t>& v) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i)
        out += (i ? ", " : "") + std::to_string(v[i]);
    return out + "]";
}

}  // namespace

std::vector<float> rotation_matrix(size_t d, uint64_t seed) {
    const size_t dim = (d + 63) / 64 * 64;
    std::unique_ptr<rabitq::Rotator<float>> rot(
        rabitq::choose_rotator_with_seed<float>(d, rabitq::RotatorType::FhtKacRotator, dim, seed));
    std::vector<float> basis(d, 0.f), matrix(d * dim);
    for (size_t j = 0; j < d; ++j) {
        basis[j] = 1;
        rot->rotate(basis.data(), matrix.data() + j * dim);
        basis[j] = 0;
    }
    return matrix;
}

build_config parse_build_config(const std::string& text,
                                const std::string& base_dir,
                                const std::vector<std::string>& extra_keys) {
    const auto v = json::parse(text);
    {
        json::value checked = v;
        for (const auto& key : extra_keys)
            checked.fields.erase(key);
        check_keys(checked,
                   {"data",
                    "doclens",
                    "rotation",
                    "partition",
                    "encoded_from",
                    "router",
                    "residual",
                    "verify_ivf",
                    "hash",
                    "keep_intermediates",
                    "threads"},
                   "config");
    }
    build_config c;
    auto resolve = [&](const std::string& text) {
        const fs::path p = text;
        return (p.is_relative() && !base_dir.empty() ? fs::path(base_dir) / p : p).string();
    };
    c.data = resolve(v.at("data").str());
    c.doclens = resolve(v.at("doclens").str());
    if (v.has("rotation")) {
        const auto& r = v.at("rotation");
        check_keys(r, {"type", "seed"}, "rotation");
        if (r.has("type") && r.at("type").str() != "fht-kac")
            throw std::invalid_argument("rotation.type must be fht-kac");
        read(r, "seed", c.rotation_seed);
    }
    if (v.has("partition")) {
        const auto& p = v.at("partition");
        check_keys(p,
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
        read(p, "sample", c.sample);
        read(p, "holdout", c.holdout);
        read(p, "parents", c.hkm.parents);
        read(p, "leaves", c.hkm.leaves);
        read(p, "coarse_points", c.hkm.coarse_points);
        read(p, "coarse_iters", c.hkm.coarse_iters);
        read(p, "leaf_iters", c.hkm.leaf_iters);
        read(p, "probes", c.hkm.probes);
        read(p, "seed", c.hkm.seed);
        read(p, "coarse_rescore", c.hkm.coarse_rescore);
        if (p.has("backend"))
            c.hkm.kind = backend_named(p.at("backend").str());
    }
    if (v.has("router")) {
        const auto& r = v.at("router");
        check_keys(r, {"bits", "serve", "leaves"}, "router");
        read(r, "bits", c.router_bits);
        read(r, "serve", c.router_serve);
        if (r.has("leaves")) {
            c.router_leaves.clear();
            for (const auto& l : r.at("leaves").items)
                c.router_leaves.push_back(l.str());
        }
    }
    if (v.has("residual")) {
        const auto& r = v.at("residual");
        check_keys(r, {"bits", "scale_search"}, "residual");
        read(r, "bits", c.residual_bits);
        if (r.has("scale_search"))
            c.residual_search = r.at("scale_search").str();
    }
    if (v.has("encoded_from"))
        c.encoded_from = resolve(v.at("encoded_from").str());
    read(v, "verify_ivf", c.verify_ivf);
    read(v, "hash", c.hash);
    read(v, "keep_intermediates", c.keep_intermediates);
    read(v, "threads", c.threads);
    for (size_t b : c.router_bits)
        if (b != 4 && b != 8)
            throw std::invalid_argument("router.bits entries must be 4 or 8");
    if (!c.router_bits.empty() &&
        std::find(c.router_bits.begin(), c.router_bits.end(), c.router_serve) ==
            c.router_bits.end())
        throw std::invalid_argument("router.serve must be one of router.bits");
    for (size_t b : c.residual_bits)
        if (b != 4 && b != 8)
            throw std::invalid_argument("residual.bits entries must be 4 or 8");
    for (const auto& l : c.router_leaves)
        if (l != "int8")
            throw std::invalid_argument("router.leaves entries must be int8");
    if (c.router_leaves.size() > 1)
        throw std::invalid_argument("router.leaves: [\"int8\"] or []");
    if (c.router_leaves.empty() && c.router_bits.empty())
        throw std::invalid_argument(
            "no router: router.leaves [\"int8\"] (default) or router.bits [4]");
    if (c.residual_search != "exact" && c.residual_search != "grid")
        throw std::invalid_argument("residual.scale_search must be exact or grid");
    if (!kernels::nearest::available(c.hkm.kind))
        throw std::invalid_argument(std::string(kernels::nearest::name(c.hkm.kind)) +
                                    " is unavailable on this CPU");
    return c;
}

std::string to_json(const build_config& c) {
    auto flag = [](bool b) {
        return b ? "true" : "false";
    };
    // Members present only when set.
    auto member = [](const char* prefix, const std::string& value, const char* suffix) {
        return value.empty() ? std::string() : prefix + json::quote(value) + suffix;
    };
    return fmt::format(
        "{{\"data\": {data},\n"
        " \"doclens\": {doclens},\n"
        " \"rotation\": {{\"type\": \"fht-kac\", \"seed\": {rotation_seed}}},\n"
        " \"partition\": {{\"sample\": {sample}, \"holdout\": {holdout}, "
        "\"parents\": {parents}, \"leaves\": {leaves}, \"coarse_points\": {coarse_points}, "
        "\"coarse_iters\": {coarse_iters}, \"leaf_iters\": {leaf_iters}, "
        "\"probes\": {probes}, \"seed\": {seed}, \"backend\": {backend}"
        "{coarse_rescore}}},\n"
        " \"router\": {{\"bits\": {router_bits}, \"serve\": {router_serve}, "
        "\"leaves\": {router_leaves}}},\n"
        " \"residual\": {{\"bits\": {residual_bits}, \"scale_search\": {scale_search}}},\n"
        "{encoded_from}"
        " \"verify_ivf\": {verify_ivf}, \"hash\": {hash}, "
        "\"keep_intermediates\": {keep_intermediates}, \"threads\": {threads}}}",
        "data"_a = json::quote(c.data),
        "doclens"_a = json::quote(c.doclens),
        "rotation_seed"_a = c.rotation_seed,
        "sample"_a = c.sample,
        "holdout"_a = c.holdout,
        "parents"_a = c.hkm.parents,
        "leaves"_a = c.hkm.leaves,
        "coarse_points"_a = c.hkm.coarse_points,
        "coarse_iters"_a = c.hkm.coarse_iters,
        "leaf_iters"_a = c.hkm.leaf_iters,
        "probes"_a = c.hkm.probes,
        "seed"_a = c.hkm.seed,
        "backend"_a = json::quote(kernels::nearest::name(c.hkm.kind)),
        "coarse_rescore"_a = c.hkm.coarse_rescore ? fmt::format(", \"coarse_rescore\": {rescore}",
                                                                "rescore"_a = c.hkm.coarse_rescore)
                                                  : std::string(),
        "router_bits"_a = list_json(c.router_bits),
        "router_serve"_a = c.router_serve,
        "router_leaves"_a = c.router_leaves.empty() ? "[]" : "[\"int8\"]",
        "residual_bits"_a = list_json(c.residual_bits),
        "scale_search"_a = json::quote(c.residual_search),
        "encoded_from"_a = member(" \"encoded_from\": ", c.encoded_from, ",\n"),
        "verify_ivf"_a = flag(c.verify_ivf),
        "hash"_a = flag(c.hash),
        "keep_intermediates"_a = flag(c.keep_intermediates),
        "threads"_a = c.threads);
}

ivf_placement parse_ivf_placement(const std::string& name) {
    // packed | aligned, then optionally -delta, then optionally -fp16 | -nofactor.
    std::string ivf_base = name;
    ivf_placement p;
    for (const auto& [suffix, f] :
         {std::pair<std::string, storage::factor_format>{"-fp16", storage::factor_format::fp16},
          {"-nofactor", storage::factor_format::none}})
        if (ivf_base.size() > suffix.size() && ivf_base.ends_with(suffix)) {
            ivf_base.resize(ivf_base.size() - suffix.size());
            p.factors = f;
        }
    if (ivf_base != "packed" && ivf_base != "aligned" && ivf_base != "packed-delta" &&
        ivf_base != "aligned-delta")
        throw std::invalid_argument(
            "IVF placement must be packed, aligned, packed-delta or aligned-delta, optionally with -fp16 or -nofactor");
    p.aligned = ivf_base.rfind("aligned", 0) == 0;
    p.delta = ivf_base.ends_with("-delta");
    p.layout = std::string("leaf-ordered") + (p.aligned ? "-aligned" : "") +
               (p.delta ? "-delta" : "") +
               (p.factors == storage::factor_format::fp16   ? "-fp16"
                : p.factors == storage::factor_format::none ? "-nofactor"
                                                            : "");
    return p;
}

void place_bundle(const std::string& source,
                  const std::string& placement,
                  const std::string& out,
                  const std::string& command,
                  const std::vector<std::string>& residual_bits,
                  const std::string& flat_layout,
                  const std::string& ivf_order,
                  const std::string& ivf_placement_name) {
    const auto ivf_place = parse_ivf_placement(ivf_placement_name);
    // flat_layout: TOKENS-PLACEMENT, i.e. 32-aligned (default), 32-compact, 8-aligned or 8-compact
    // (search/stages/doc_filter/flat_store.hpp).
    std::string flat_name_canonical;
    const search::flat_build_options flat_options =
        search::flat_layout_options(flat_layout, &flat_name_canonical);
    namespace fs = std::filesystem;
    const storage::bundle src(source);
    if (fs::exists(out))
        throw std::invalid_argument("refusing to overwrite " + out);
    const bool place_docs = placement != "-";
    if (!place_docs && ivf_order.empty())
        throw std::invalid_argument("nothing to place: no document or IVF order");
    const auto order = place_docs ? read_vector<uint32_t>(placement) : std::vector<uint32_t>{};
    mvr_index index(src.file("rotation.bin"), quantized_payload_mode::RoutingOnly);
    index.set_doc_mapping(load_doclens(src.file("documents.bin")));
    if (place_docs && order.size() != index.num_docs)
        throw std::invalid_argument("placement must list every document");
    const auto flat_source = src.tier_file("flat");
    const search::flat_store flat(flat_source, index, search::flat_store::verify::lean);
    const uint64_t signs = flat.signs_identity();
    const fs::path staging = out + ".partial";
    storage::bundle_writer w(staging.string());
    w.record_hashes(true);
    w.place(src.file("rotation.bin"), {"rotation.bin", "rotation"});
    w.place(src.file("documents.bin"), {"documents.bin", "documents"});
    const auto started = std::chrono::steady_clock::now();
    // The orders applied here, stored with the source's (storage/bundle.hpp: orders/) under the
    // names order_name gives them, unless the source already holds one of that name.
    std::vector<std::pair<std::string, std::vector<uint32_t>>> applied;
    if (place_docs)
        applied.emplace_back(
            storage::order_path("doc", storage::order_name(order, "doc", placement, "given")),
            order);
    if (!ivf_order.empty()) {
        auto ivf = read_vector<uint32_t>(ivf_order);
        storage::check_order(ivf, size_t(src.partitions()), "IVF");
        applied.emplace_back(
            storage::order_path("ivf", storage::order_name(ivf, "ivf", ivf_order, "given")),
            std::move(ivf));
    }
    for (const auto& f : src.files()) {
        if (f.kind == "doc_order" || f.kind == "ivf_order") {
            w.place(src.file(f.path), {f.path, f.kind, "", f.layout});
            for (const auto& a : applied)
                if (a.first == f.path && read_vector<uint32_t>(src.file(f.path)) != a.second)
                    throw std::invalid_argument("the source bundle's " + f.path +
                                                " differs from the order applied; rename the file");
            std::erase_if(applied, [&](const auto& a) { return a.first == f.path; });
        }
        if (f.kind == "router")
            w.place(src.file(f.path), {f.path, "router", f.bits, "", "router", "rabitq-" + f.bits});
        if (f.kind == "router_leaves")
            w.place(src.file(f.path), {f.path, "router_leaves", f.bits, f.layout, "router_leaves"});
        // Positions in bucket-id order: valid for any IVF layout and flat placement.
        if (f.kind == "ivf_lookup" &&
            f.path == fs::relative(src.tier_file("ivf_lookup"), src.dir()).string())
            w.place(src.file(f.path), {f.path, "ivf_lookup", "", f.layout, "ivf_lookup"});
        if (f.kind == "ivf" && f.path == fs::relative(src.tier_file("ivf"), src.dir()).string()) {
            if (ivf_order.empty()) {
                w.place(src.file(f.path), {f.path, "ivf", f.bits, f.layout, "ivf"});
            } else {  // clusters stored in ivf_order (cluster ids unchanged)
                fs::create_directories(staging / "base/ivf");
                const std::string& layout = ivf_place.layout;
                const std::string path = "base/ivf/" + f.bits + "bit." + layout + ".bin";
                storage::relayout_persisted_ivf(src.file(f.path),
                                                w.file(path),
                                                read_vector<uint32_t>(ivf_order),
                                                ivf_place.aligned,
                                                ivf_place.delta,
                                                ivf_place.factors);
                w.add({path, "ivf", f.bits, layout, "ivf"});
            }
        }
        if (!place_docs && (f.kind == "flat" || f.kind == "residual") &&
            (f.path == fs::relative(src.tier_file("flat"), src.dir()).string() ||
             f.path == fs::relative(src.tier_file("residual4"), src.dir()).string() ||
             f.path == fs::relative(src.tier_file("residual8"), src.dir()).string())) {
            const std::string tier = f.kind == "flat" ? "flat" : "residual" + f.bits;
            w.place(src.file(f.path), {f.path, f.kind, f.bits, f.layout, tier});
        }
    }
    if (place_docs) {
        fs::create_directories(staging / "base/flat");
        fs::create_directories(staging / "base/residual");
        const std::string flat_name = flat_name_canonical + "-ordered",
                          flat_path = "base/flat/1bit." + flat_name + ".bin";
        search::relayout_disk_flat(index, flat_source, w.file(flat_path), order, flat_options);
        w.add({flat_path, "flat", "1", flat_name, "flat"});
        for (const std::string bits : residual_bits) {
            const std::string tier = std::string("residual") + bits, from = src.tier_file(tier);
            if (from.empty())
                continue;
            const std::string path =
                std::string("base/residual/") + bits + "bit.grouped-ordered.bin";
            search::repack_disk_residual(index, from, w.file(path), &order, &signs);
            w.add({path, "residual", bits, "grouped-ordered", tier});
        }
    }
    for (const auto& [path, values] : applied) {
        fs::create_directories(staging / "orders");
        std::ofstream o(w.file(path), std::ios::binary);
        o.write(reinterpret_cast<const char*>(values.data()),
                std::streamsize(values.size() * sizeof(uint32_t)));
        o.close();
        if (!o)
            throw std::runtime_error("cannot write " + w.file(path));
        const std::string what = path.substr(path.find('/') + 1, 3);
        w.add({path, storage::order_kind(what), "", fs::path(path).stem().string().substr(4)});
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    w.publish(
        {src.dim(), index.padded_dim, src.tokens(), src.documents(), src.partitions()},
        "{\"created\": " + json::quote(storage::utc_timestamp()) +
            ", \"tool\": \"place_bundle\", \"command\": " + json::quote(command) +
            ", \"source\": " + json::quote(fs::absolute(source).string()) +
            ", \"source_id\": " + json::quote(src.id()) + ", \"placement\": " +
            json::quote(place_docs ? fs::absolute(placement).string() : std::string("-")) +
            ", \"ivf_order\": " +
            json::quote(ivf_order.empty() ? std::string("") : fs::absolute(ivf_order).string()) +
            ", \"seconds\": " + std::to_string(seconds) + "}");
    fs::rename(staging, out);
}
}  // namespace mars::construction
