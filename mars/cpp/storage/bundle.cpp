// The index bundle (storage/bundle.hpp): manifest parsing and checks, the writer, bundle
// assembly from separately built files, and the CRC32C used for the manifest's hashes.
#include "storage/bundle.hpp"
#include <fcntl.h>
#include <fmt/format.h>
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include "core/doc_format.hpp"
#include "io/striped_file.hpp"
namespace fs = std::filesystem;
using namespace fmt::literals;

namespace mars::storage {
namespace {
std::string read_text(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    std::ostringstream out;
    out << in.rdbuf();
    return out.str();
}

// The first bytes of each kind of tier file (none for documents).
std::string magic_of(const std::string& kind) {
    if (kind == "rotation")
        return std::string(doc_format::kMagic, 8);
    if (kind == "ivf")
        return "CHIVF003";
    if (kind == "ivf_lookup")
        return "CHIVFLK1";
    if (kind == "flat")
        return "CHFLAT03";
    if (kind == "router")
        return "CHRTR001";
    if (kind == "router_leaves")
        return "MRSRLI8";  // then the format: 2 (sq8) or 1 (int8-residual)
    if (kind == "residual")
        return "CHR2R4";  // then the format version: 02 (grouped) or 03 (codes only)
    return "";
}

void check_magic(const std::string& path, const std::string& kind) {
    const std::string expected = magic_of(kind);
    if (expected.empty())
        return;
    std::string got(expected.size(), '\0');
    // A file striped over drives (io/striped_file.hpp) has its magic in the first unit.
    if (io::has_stripes(path)) {
        io::pread_striped(io::striped_handle(path, O_RDONLY).view(), got.data(), got.size(), 0);
    } else {
        std::ifstream in(path, std::ios::binary);
        in.read(got.data(), std::streamsize(got.size()));
        if (!in)
            got.clear();
    }
    if (got != expected)
        throw std::runtime_error("bundle file " + path + " is not a " + kind + " file");
}

std::string hex32(uint32_t v) {
    return fmt::format("{value:08x}", "value"_a = v);
}

std::string random_id() {
    std::random_device rd;
    std::string out;
    for (int i = 0; i < 4; ++i)
        out += hex32(rd());
    return out;
}
}  // namespace

// CRC-32C with the SSE4.2 crc32 instruction (8 bytes per step, then the tail bytes), standard
// initial value and final inversion, read in 8 MiB blocks.
uint32_t crc32c_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in)
        throw std::runtime_error("cannot open " + path);
    std::vector<char> buffer(size_t(8) << 20);
    uint64_t crc = 0xFFFFFFFFu;
    while (in) {
        in.read(buffer.data(), std::streamsize(buffer.size()));
        const size_t n = size_t(in.gcount());
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            uint64_t w;
            std::memcpy(&w, buffer.data() + i, 8);
            crc = _mm_crc32_u64(crc, w);
        }
        for (; i < n; ++i)
            crc = _mm_crc32_u8(uint32_t(crc), uint8_t(buffer[i]));
    }
    return uint32_t(crc) ^ 0xFFFFFFFFu;
}

namespace {
// The same CRC-32C over bytes in memory, on one thread.
uint32_t crc32c_sequential(const uint8_t* p, size_t n) {
    uint64_t crc = 0xFFFFFFFFu;
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        crc = _mm_crc32_u64(crc, w);
    }
    for (; i < n; ++i)
        crc = _mm_crc32_u8(uint32_t(crc), p[i]);
    return uint32_t(crc) ^ 0xFFFFFFFFu;
}

// GF(2) matrix helpers of zlib's crc32_combine, for the reflected Castagnoli polynomial: a 32 x 32
// bit matrix is 32 column words; gf2_times multiplies it by a vector, gf2_square squares it.
uint32_t gf2_times(const uint32_t* mat, uint32_t vec) {
    uint32_t sum = 0;
    for (; vec; vec >>= 1, ++mat)
        if (vec & 1)
            sum ^= *mat;
    return sum;
}

void gf2_square(uint32_t* square, const uint32_t* mat) {
    for (int n = 0; n < 32; ++n)
        square[n] = gf2_times(mat, mat[n]);
}
}  // namespace

uint32_t crc32c_combine(uint32_t crc1, uint32_t crc2, uint64_t len2) {
    if (!len2)
        return crc1;
    uint32_t even[32], odd[32];
    odd[0] = 0x82F63B78u;  // the operator for one zero bit
    for (uint32_t n = 1, row = 1; n < 32; ++n, row <<= 1)
        odd[n] = row;
    gf2_square(even, odd);  // two zero bits
    gf2_square(odd, even);  // four
    do {                    // apply len2 zero bytes to crc1
        gf2_square(even, odd);
        if (len2 & 1)
            crc1 = gf2_times(even, crc1);
        len2 >>= 1;
        if (!len2)
            break;
        gf2_square(odd, even);
        if (len2 & 1)
            crc1 = gf2_times(odd, crc1);
        len2 >>= 1;
    } while (len2);
    return crc1 ^ crc2;
}

uint32_t crc32c_bytes(const uint8_t* data, size_t bytes, int threads) {
    constexpr size_t chunk = size_t(64) << 20;
    const size_t chunks = (bytes + chunk - 1) / chunk;
    if (chunks <= 1)
        return crc32c_sequential(data, bytes);
    std::vector<uint32_t> part(chunks);
    if (threads <= 0)
        threads = omp_get_max_threads();
#pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
    for (size_t c = 0; c < chunks; ++c)
        part[c] = crc32c_sequential(data + c * chunk, std::min(chunk, bytes - c * chunk));
    uint32_t crc = part[0];
    for (size_t c = 1; c < chunks; ++c)
        crc = crc32c_combine(crc, part[c], std::min(chunk, bytes - c * chunk));
    return crc;
}

bool bundle::is_bundle(const std::string& dir) {
    return fs::is_regular_file(fs::path(dir) / "manifest.json");
}

bundle::bundle(const std::string& dir, std::map<std::string, std::string> layouts)
    : dir_(dir), overrides_(std::move(layouts)) {
    const auto m = json::parse(read_text((fs::path(dir) / "manifest.json").string()));
    if (m.at("format").str() != format)
        throw std::runtime_error("unsupported bundle format " + m.at("format").str());
    id_ = m.at("bundle_id").str();
    documents_ = m.at("documents").u64();
    tokens_ = m.at("tokens").u64();
    partitions_ = m.at("partitions").u64();
    dim_ = m.at("dim").u64();
    for (const auto& [path, f] : m.at("files").fields) {
        if (path.empty() || path[0] == '/' || path.find("..") != std::string::npos)
            throw std::runtime_error("bundle path escapes the bundle: " + path);
        bundle_file entry{path,
                          f.at("kind").str(),
                          f.has("layout") ? f.at("layout").str() : "",
                          f.has("bits") ? f.at("bits").str() : "",
                          f.has("crc32c") ? f.at("crc32c").str() : "",
                          f.at("bytes").u64()};
        const std::string full = file(path);
        // A tier file may be striped over drives: PATH.stripes lists its shards
        // (io/striped_file.hpp).
        const bool striped = io::has_stripes(full);
        if (!striped && !fs::is_regular_file(full))
            throw std::runtime_error("bundle file missing: " + full);
        if ((striped ? io::striped_handle(full, O_RDONLY).size() : fs::file_size(full)) !=
            entry.bytes)
            throw std::runtime_error("bundle file size differs from the manifest: " + full);
        check_magic(full, entry.kind);
        // The file name <bits>.<layout>.bin must agree with the manifest's layout.
        if (!entry.layout.empty() &&
            fs::path(path).filename().string().find("." + entry.layout + ".") == std::string::npos)
            throw std::runtime_error("bundle file name does not match its layout " + entry.layout +
                                     ": " + path);
        files_.push_back(entry);
    }
    for (const auto& [name, t] : m.at("tiers").fields) {
        tier entry;
        entry.serve = t.at("serve").str();
        for (const auto& [layout, path] : t.at("layouts").fields) {
            bool listed = false;
            for (const auto& f : files_)
                listed = listed || f.path == path.str();
            if (!listed)
                throw std::runtime_error("tier " + name + " names an unlisted file " + path.str());
            entry.layouts[layout] = path.str();
        }
        if (!entry.layouts.count(entry.serve))
            throw std::runtime_error("tier " + name + " serves a missing layout " + entry.serve);
        tiers_[name] = entry;
    }
    for (const auto& [name, layout] : overrides_) {
        auto it = tiers_.find(name);
        if (it == tiers_.end())
            throw std::invalid_argument("layout override names tier " + name +
                                        ", which this bundle lacks");
        if (!it->second.layouts.count(layout))
            throw std::invalid_argument("layout override: tier " + name + " has no layout " +
                                        layout);
    }
}

std::string bundle::file(const std::string& relative) const {
    return (fs::path(dir_) / relative).string();
}

std::string bundle::tier_layout(const std::string& name) const {
    auto it = tiers_.find(name);
    if (it == tiers_.end())
        return "";
    auto chosen = overrides_.find(name);
    return chosen != overrides_.end() ? chosen->second : it->second.serve;
}

std::string bundle::tier_file(const std::string& name) const {
    auto it = tiers_.find(name);
    if (it == tiers_.end())
        return "";
    return file(it->second.layouts.at(tier_layout(name)));
}

bundle_writer::bundle_writer(std::string dir) : dir_(std::move(dir)) {
    if (fs::exists(fs::path(dir_) / "manifest.json"))
        throw std::invalid_argument("refusing to overwrite " + dir_);
    fs::create_directories(dir_);
}

std::string bundle_writer::file(const std::string& relative) const {
    return (fs::path(dir_) / relative).string();
}

void bundle_writer::add(bundle_entry e) {
    if (e.path.empty() || e.path[0] == '/' || e.path.find("..") != std::string::npos)
        throw std::invalid_argument("bundle path escapes the bundle: " + e.path);
    if (!fs::is_regular_file(file(e.path)))
        throw std::invalid_argument("bundle file missing: " + file(e.path));
    for (const auto& other : entries_)
        if (other.path == e.path)
            throw std::invalid_argument("bundle file added twice: " + e.path);
    check_magic(file(e.path), e.kind);
    if (e.tier_layout.empty())
        e.tier_layout = e.layout;
    if (!e.tier.empty() && e.tier_layout.empty())
        throw std::invalid_argument("tier file without a layout: " + e.path);
    entries_.push_back(std::move(e));
}

void bundle_writer::add_known(bundle_entry e, uint64_t bytes, uint32_t crc) {
    if (e.path.empty() || e.path[0] == '/' || e.path.find("..") != std::string::npos)
        throw std::invalid_argument("bundle path escapes the bundle: " + e.path);
    const std::string full = file(e.path);
    const uint64_t size = io::has_stripes(full) ? io::striped_handle(full, O_RDONLY).size()
                          : fs::is_regular_file(full)
                              ? fs::file_size(full)
                              : throw std::invalid_argument("bundle file missing: " + full);
    if (size != bytes)
        throw std::invalid_argument("bundle file size differs from its record: " + full);
    for (const auto& other : entries_)
        if (other.path == e.path)
            throw std::invalid_argument("bundle file added twice: " + e.path);
    check_magic(full, e.kind);
    if (e.tier_layout.empty())
        e.tier_layout = e.layout;
    if (!e.tier.empty() && e.tier_layout.empty())
        throw std::invalid_argument("tier file without a layout: " + e.path);
    known_[e.path] = {bytes, crc};
    entries_.push_back(std::move(e));
}

void bundle_writer::place(const std::string& source, bundle_entry e, bool link) {
    if (!fs::is_regular_file(source))
        throw std::invalid_argument("bundle input missing: " + source);
    check_magic(source, e.kind);
    const fs::path target = file(e.path);
    fs::create_directories(target.parent_path());
    std::error_code linked;
    if (link)
        fs::create_hard_link(source, target, linked);
    if (!link || linked)
        fs::copy_file(source, target);
    add(std::move(e));
}

void bundle_writer::publish(const bundle_shape& shape, const std::string& build) {
    std::string m = fmt::format(
        "{{\n"
        "  \"format\": {format},\n"
        "  \"bundle_id\": {id},\n"
        "  \"generation\": 1,\n"
        "  \"dim\": {dim}, \"padded_dim\": {padded_dim}, \"tokens\": {tokens}, "
        "\"documents\": {documents}, \"partitions\": {partitions},\n"
        "  \"files\": {{",
        "format"_a = json::quote(bundle::format),
        "id"_a = json::quote(random_id()),
        "dim"_a = shape.dim,
        "padded_dim"_a = shape.padded_dim,
        "tokens"_a = shape.tokens,
        "documents"_a = shape.documents,
        "partitions"_a = shape.partitions);
    auto out = std::back_inserter(m);
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& f = entries_[i];
        fmt::format_to(out,
                       "{comma}\n    {path}: {{\"kind\": {kind}",
                       "comma"_a = i ? "," : "",
                       "path"_a = json::quote(f.path),
                       "kind"_a = json::quote(f.kind));
        if (!f.bits.empty())
            fmt::format_to(out, ", \"bits\": {bits}", "bits"_a = json::quote(f.bits));
        if (!f.layout.empty())
            fmt::format_to(out,
                           ", \"layout\": {layout}, \"page_bytes\": 4096",
                           "layout"_a = json::quote(f.layout));
        const auto known = known_.find(f.path);
        fmt::format_to(
            out,
            ", \"bytes\": {bytes}",
            "bytes"_a = known != known_.end() ? known->second.first : fs::file_size(file(f.path)));
        if (hash_)
            fmt::format_to(
                out,
                ", \"crc32c\": {crc32c}",
                "crc32c"_a = json::quote(hex32(known != known_.end() ? known->second.second
                                                                     : crc32c_file(file(f.path)))));
        m += "}";
    }
    // Tiers in the order their first layout was added; the served layout is the one marked
    // serve, else the first.
    std::vector<std::string> tiers;
    for (const auto& f : entries_)
        if (!f.tier.empty() && std::find(tiers.begin(), tiers.end(), f.tier) == tiers.end())
            tiers.push_back(f.tier);
    m += "\n  },\n  \"tiers\": {";
    for (size_t t = 0; t < tiers.size(); ++t) {
        std::string serve, layouts;
        for (const auto& f : entries_) {
            if (f.tier != tiers[t])
                continue;
            if (serve.empty() || f.serve)
                serve = f.tier_layout;
            fmt::format_to(std::back_inserter(layouts),
                           "{comma}{layout}: {path}",
                           "comma"_a = layouts.empty() ? "" : ", ",
                           "layout"_a = json::quote(f.tier_layout),
                           "path"_a = json::quote(f.path));
        }
        fmt::format_to(out,
                       "{comma}\n    {tier}: {{\"serve\": {serve}, \"layouts\": {{{layouts}}}}}",
                       "comma"_a = t ? "," : "",
                       "tier"_a = json::quote(tiers[t]),
                       "serve"_a = json::quote(serve),
                       "layouts"_a = layouts);
    }
    fmt::format_to(
        out, "\n  }},\n  \"build\": {build}\n}}\n", "build"_a = build.empty() ? "{}" : build);
    const fs::path manifest = fs::path(dir_) / "manifest.json",
                   partial = fs::path(dir_) / "manifest.json.partial";
    {
        std::ofstream out(partial);
        out << m;
        if (!out)
            throw std::runtime_error("cannot write " + partial.string());
    }
    json::parse(read_text(partial.string()));  // well-formed (the build object included)
    fs::rename(partial, manifest);
    try {
        bundle check(dir_);
    } catch (...) {
        fs::rename(manifest, partial);  // not a bundle until it checks out
        throw;
    }
}

std::string utc_timestamp() {
    const std::time_t t = std::time(nullptr);
    char b[32];
    std::strftime(b, sizeof(b), "%Y-%m-%dT%H:%M:%SZ", std::gmtime(&t));
    return b;
}

void add_to_bundle(const std::string& dir,
                   const bundle_entry& e,
                   const std::pair<uint64_t, uint32_t>* known) {
    const bundle before(dir);
    if (e.path.empty() || e.path[0] == '/' || e.path.find("..") != std::string::npos)
        throw std::invalid_argument("bundle path escapes the bundle: " + e.path);
    if (!e.tier.empty() && !before.tier_file(e.tier).empty())
        throw std::invalid_argument("bundle already has tier " + e.tier);
    for (const auto& f : before.files())
        if (f.path == e.path)
            throw std::invalid_argument("bundle already lists " + e.path);
    const std::string full = before.file(e.path);
    const bool striped = io::has_stripes(full);
    if (!striped && !fs::is_regular_file(full))
        throw std::invalid_argument("bundle file missing: " + full);
    if (striped && !known)
        throw std::invalid_argument("add_to_bundle: a striped file needs its size and CRC32C");
    check_magic(full, e.kind);
    const std::string layout = e.tier_layout.empty() ? e.layout : e.tier_layout;
    if (!e.tier.empty() && layout.empty())
        throw std::invalid_argument("tier file without a layout: " + e.path);
    // Hash the new file when the manifest hashes its files.
    bool hashed = !before.files().empty();
    for (const auto& f : before.files())
        hashed = hashed && !f.hash.empty();
    std::string file_entry = fmt::format(",\n    {path}: {{\"kind\": {kind}",
                                         "path"_a = json::quote(e.path),
                                         "kind"_a = json::quote(e.kind));
    auto out = std::back_inserter(file_entry);
    if (!e.bits.empty())
        fmt::format_to(out, ", \"bits\": {bits}", "bits"_a = json::quote(e.bits));
    if (!e.layout.empty())
        fmt::format_to(out,
                       ", \"layout\": {layout}, \"page_bytes\": 4096",
                       "layout"_a = json::quote(e.layout));
    const uint64_t bytes = known ? known->first : fs::file_size(full);
    if (striped && io::striped_handle(full, O_RDONLY).size() != bytes)
        throw std::invalid_argument(
            "add_to_bundle: striped file size differs from the given size: " + full);
    fmt::format_to(out, ", \"bytes\": {bytes}", "bytes"_a = bytes);
    if (hashed)
        fmt::format_to(out,
                       ", \"crc32c\": {crc32c}",
                       "crc32c"_a = json::quote(hex32(known ? known->second : crc32c_file(full))));
    file_entry += "}";
    const std::string tier_entry =
        e.tier.empty()
            ? std::string()
            : fmt::format(",\n    {tier}: {{\"serve\": {serve}, \"layouts\": {{{serve}: {path}}}}}",
                          "tier"_a = json::quote(e.tier),
                          "serve"_a = json::quote(layout),
                          "path"_a = json::quote(e.path));
    // The manifest is edited as text in the form bundle_writer::publish writes it: the new file
    // goes at the end of "files", the new tier at the end of "tiers".
    const fs::path manifest = fs::path(dir) / "manifest.json",
                   partial = fs::path(dir) / "manifest.json.partial";
    std::string text = read_text(manifest.string());
    const std::string files_end = "\n  },\n  \"tiers\": {", tiers_end = "\n  },\n  \"build\": ";
    const size_t f = text.find(files_end);
    if (f == std::string::npos)
        throw std::runtime_error("unexpected manifest layout (files): " + manifest.string());
    text.insert(f, file_entry);
    const size_t t = text.find(tiers_end, f + file_entry.size() + files_end.size());
    if (t == std::string::npos)
        throw std::runtime_error("unexpected manifest layout (tiers): " + manifest.string());
    text.insert(t, tier_entry);
    {
        std::ofstream out(partial);
        out << text;
        if (!out)
            throw std::runtime_error("cannot write " + partial.string());
    }
    json::parse(read_text(partial.string()));
    const fs::path backup = fs::path(dir) / "manifest.json.before";
    fs::copy_file(manifest, backup, fs::copy_options::overwrite_existing);
    fs::rename(partial, manifest);
    try {
        const bundle after(dir);
        if (!e.tier.empty() && after.tier_file(e.tier) != full)
            throw std::runtime_error("added tier does not resolve");
        if (std::none_of(after.files().begin(), after.files().end(), [&](const bundle_file& f) {
                return f.path == e.path;
            }))
            throw std::runtime_error("added file is not listed");
    } catch (...) {
        fs::rename(backup, manifest);
        throw;
    }
    fs::remove(backup);
}

std::string order_kind(const std::string& what) {
    if (what != "doc" && what != "ivf")
        throw std::invalid_argument("order kind must be doc or ivf, got " + what);
    return what + "_order";
}

std::string order_path(const std::string& what, const std::string& name) {
    order_kind(what);
    if (name.empty() ||
        name.find_first_not_of("abcdefghijklmnopqrstuvwxyz"
                               "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_+") != std::string::npos)
        throw std::invalid_argument("order name must be letters, digits, -, _ or +: " + name);
    return "orders/" + what + "." + name + ".u32";
}

std::string order_name(const std::vector<uint32_t>& order,
                       const std::string& what,
                       const std::string& given,
                       const std::string& computed) {
    bool identity = true;
    for (size_t i = 0; i < order.size() && identity; ++i)
        identity = order[i] == uint32_t(i);
    if (identity)
        return "identity";
    if (given.empty())
        return computed;
    std::string name = fs::path(given).filename().string();
    if (name.ends_with(".u32"))
        name.resize(name.size() - 4);
    if (name.starts_with(what + ".") && name.size() > what.size() + 1)
        name = name.substr(what.size() + 1);
    for (char& ch : name)
        if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '_' && ch != '+')
            ch = '-';
    return name.empty() ? std::string("given") : name;
}

void check_order(const std::vector<uint32_t>& order, size_t n, const std::string& what) {
    if (order.size() != n)
        throw std::invalid_argument(what + " order lists " + std::to_string(order.size()) +
                                    " entries, expected " + std::to_string(n));
    std::vector<bool> seen(n, false);
    for (uint32_t v : order) {
        if (v >= n || seen[v])
            throw std::invalid_argument(what + " order is not a permutation");
        seen[v] = true;
    }
}

void add_order(const std::string& dir,
               const std::string& what,
               const std::string& name,
               const std::vector<uint32_t>& order) {
    const bundle b(dir);
    const std::string path = order_path(what, name);
    check_order(order, size_t(what == "doc" ? b.documents() : b.partitions()), what);
    const fs::path full = fs::path(dir) / path;
    if (fs::exists(full))
        throw std::invalid_argument("bundle already has " + path);
    fs::create_directories(full.parent_path());
    {
        std::ofstream out(full, std::ios::binary);
        out.write(reinterpret_cast<const char*>(order.data()),
                  std::streamsize(order.size() * sizeof(uint32_t)));
        if (!out)
            throw std::runtime_error("cannot write " + full.string());
    }
    try {
        add_to_bundle(dir, {path, order_kind(what), "", name});
    } catch (...) {
        fs::remove(full);
        throw;
    }
}

void verify_bundle(const std::string& dir, bool require_hashes) {
    const bundle b(dir);
    for (const auto& f : b.files()) {
        if (f.hash.empty()) {
            if (require_hashes)
                throw std::runtime_error("bundle file has no recorded hash: " + f.path);
            continue;
        }
        if (hex32(crc32c_file(b.file(f.path))) != f.hash)
            throw std::runtime_error("bundle file hash mismatch: " + f.path);
    }
}
}  // namespace mars::storage
