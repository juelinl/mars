// Parsing and validation of the library settings (config/settings.hpp).
#include "config/settings.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <fstream>
#include <map>
#include <stdexcept>

namespace mars {
using namespace fmt::literals;

namespace {
// The keys a settings file may hold. Device profiles (mars_search --device) use the I/O ones; the
// others set what mars_search also sets with its flags.
const std::vector<std::string> all_keys = {
    "MARS_URING_DEPTH",
    "MARS_URING_MAX_DEPTH",
    "MARS_URING_POLL_BUDGET",
    "MARS_URING_FLAGS",
    "MARS_IVF_PARTITION_IO_WORKERS",
    "MARS_DISK_COALESCE_GAP",
    "MARS_DIRECT_ALIGN",
    "MARS_IVF_REDUCE",
    "MARS_IVF_REDUCE_WORKERS",
    "MARS_IVF_REDUCE_PASSES",
    "MARS_IVF_DENSE_IDS",
    "MARS_REFINE_BACKEND",
    "MARS_REFINE_QUERY_BITS",
    "MARS_RERANK_KERNEL",
    "MARS_RERANK_QUERY_BITS",
    "MARS_DISK_STREAM",
    "MARS_DISK_COALESCE",
    "MARS_FETCH_BACKEND",
    "MARS_IVF_REGROUP",
    "MARS_IVF_QUERY_BITS",
    "MARS_IVF_QUERY_SCALE",
};

// The KEY=VALUE lines of `path` (# starts a comment; blank lines are skipped). `what` names the
// file in error messages.
std::map<std::string, std::string> read_values(const std::string& path, const char* what) {
    std::ifstream in(path);
    if (!in)
        throw std::invalid_argument(std::string(what) + " unreadable: " + path);
    std::map<std::string, std::string> values;
    std::string line;
    size_t number = 0;
    while (std::getline(in, line)) {
        ++number;
        const auto hash = line.find('#');
        if (hash != std::string::npos)
            line.resize(hash);
        auto trim = [](std::string s) {
            const auto b = s.find_first_not_of(" \t\r"), e = s.find_last_not_of(" \t\r");
            return b == std::string::npos ? std::string() : s.substr(b, e - b + 1);
        };
        line = trim(line);
        if (line.empty())
            continue;
        const auto eq = line.find('=');
        if (eq == std::string::npos)
            throw std::invalid_argument(std::string(what) + " line " + std::to_string(number) +
                                        ": expected KEY=VALUE");
        values[trim(line.substr(0, eq))] = trim(line.substr(eq + 1));
    }
    return values;
}

void check_keys(const std::map<std::string, std::string>& values, const char* what) {
    for (const auto& [key, value] : values) {
        if (std::find(all_keys.begin(), all_keys.end(), key) == all_keys.end())
            throw std::invalid_argument(std::string(what) + ": unknown library setting " + key);
    }
}

}  // namespace

namespace {

size_t parse_size(const std::string& key, const std::string& text) {
    if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument(key + " must be a nonnegative integer");
    try {
        return size_t(std::stoull(text));
    } catch (...) {
        throw std::invalid_argument(key + " out of range");
    }
}

bool parse_flag(const std::string& key, const std::string& text) {
    if (text == "1")
        return true;
    if (text == "0")
        return false;
    throw std::invalid_argument(key + " must be 0 or 1");
}

std::string parse_choice(const std::string& key,
                         const std::string& text,
                         std::initializer_list<const char*> options) {
    for (const char* o : options)
        if (text == o)
            return text;
    std::string list;
    for (const char* o : options)
        list += (list.empty() ? "" : ", ") + std::string(o);
    throw std::invalid_argument(key + " must be one of " + list);
}

std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\')
            out += '\\';
        out += c;
    }
    return out + "\"";
}

template <class T>
std::string opt(const std::optional<T>& v) {
    if (!v)
        return "null";
    if constexpr (std::is_same_v<T, std::string>)
        return quote(*v);
    else if constexpr (std::is_same_v<T, bool>)
        return *v ? "true" : "false";
    else
        return std::to_string(*v);
}

}  // namespace

settings settings::from_values(const std::map<std::string, std::string>& values) {
    check_keys(values, "settings");
    return parse(values);
}

std::map<std::string, std::string> settings::read_file(const std::string& path) {
    auto values = read_values(path, "settings file");
    check_keys(values, path.c_str());
    return values;
}

settings settings::parse(const std::map<std::string, std::string>& values) {
    settings s;
    auto get = [&](const char* key) -> std::optional<std::string> {
        const auto it = values.find(key);
        if (it == values.end())
            return std::nullopt;
        return it->second;
    };
    // io_uring
    if (auto v = get("MARS_URING_DEPTH"))
        s.uring.depth = parse_size("MARS_URING_DEPTH", *v);
    if (auto v = get("MARS_URING_MAX_DEPTH"))
        s.uring.max_depth = parse_size("MARS_URING_MAX_DEPTH", *v);
    if (auto v = get("MARS_URING_POLL_BUDGET"))
        s.uring.poll_budget = parse_size("MARS_URING_POLL_BUDGET", *v);
    if (auto v = get("MARS_URING_FLAGS"))
        s.uring.flags = *v;
    // Selection
    auto& ivf = s.ivf;
    if (auto v = get("MARS_IVF_REDUCE")) {
        if (*v == "partition" || *v == "deferred")
            throw std::invalid_argument("MARS_IVF_REDUCE=" + *v +
                                        " was removed; use partitioned, merge or dense");
        ivf.reduce = parse_choice("MARS_IVF_REDUCE", *v, {"partitioned", "merge", "dense"});
    }
    if (auto v = get("MARS_IVF_QUERY_BITS"))
        ivf.scan_query_bits =
            unsigned(std::stoul(parse_choice("MARS_IVF_QUERY_BITS", *v, {"16", "4", "1"})));
    if (auto v = get("MARS_IVF_QUERY_SCALE"))
        ivf.scan_query_scale = parse_choice("MARS_IVF_QUERY_SCALE", *v, {"query", "token"});
    if (auto v = get("MARS_IVF_REGROUP"))
        ivf.regroup = parse_choice("MARS_IVF_REGROUP", *v, {"bins16", "csr"});
    if (auto v = get("MARS_IVF_REDUCE_WORKERS")) {
        ivf.reduce_workers = *v == "auto" ? 0 : parse_size("MARS_IVF_REDUCE_WORKERS", *v);
    }
    if (auto v = get("MARS_IVF_REDUCE_PASSES"))
        ivf.reduce_passes =
            unsigned(std::stoul(parse_choice("MARS_IVF_REDUCE_PASSES", *v, {"1", "2"})));
    if (auto v = get("MARS_IVF_REDUCE_STATE"))
        ivf.reduce_state = parse_choice("MARS_IVF_REDUCE_STATE", *v, {"auto", "64"});
    if (auto v = get("MARS_IVF_DENSE_IDS"))
        ivf.dense_ids = parse_choice("MARS_IVF_DENSE_IDS", *v, {"direct", "identity", "permuted"});
    // Partition loader
    auto& part = s.partition;
    if (auto v = get("MARS_IVF_PARTITION_IO_WORKERS"))
        part.io_workers = parse_size("MARS_IVF_PARTITION_IO_WORKERS", *v);
    if (!part.io_workers || part.io_workers > 256)
        throw std::invalid_argument("partition I/O workers must be 1..256");
    // Refinement and reranking
    if (auto v = get("MARS_REFINE_BACKEND"))
        s.refine.backend = parse_choice("MARS_REFINE_BACKEND", *v, {"lut", "amx", "vnni", "auto"});
    if (auto v = get("MARS_REFINE_QUERY_BITS")) {
        s.refine.query_bits = parse_size("MARS_REFINE_QUERY_BITS", *v);
        if (s.refine.query_bits != 8 && s.refine.query_bits != 16)
            throw std::invalid_argument("MARS_REFINE_QUERY_BITS must be 8 or 16");
    }
    if (auto v = get("MARS_RERANK_KERNEL"))
        s.rerank.kernel = parse_choice(
            "MARS_RERANK_KERNEL", *v, {"blocked", "pairwise", "vnni", "amx", "scalar", "auto"});
    if (auto v = get("MARS_RERANK_QUERY_BITS")) {
        s.rerank.query_bits = parse_size("MARS_RERANK_QUERY_BITS", *v);
        if (s.rerank.query_bits != 8 && s.rerank.query_bits != 16)
            throw std::invalid_argument("MARS_RERANK_QUERY_BITS must be 8 or 16");
    }
    // SSD reads
    if (auto v = get("MARS_DISK_STREAM"))
        s.disk.stream = parse_flag("MARS_DISK_STREAM", *v);
    if (auto v = get("MARS_FETCH_BACKEND"))
        s.disk.fetch_backend =
            parse_choice("MARS_FETCH_BACKEND", *v, {"pread", "inline", "stream", "cross"});
    if (auto v = get("MARS_DISK_COALESCE"))
        s.disk.coalesce_reads = parse_choice("MARS_DISK_COALESCE", *v, {"0", "1"}) == "1";
    if (auto v = get("MARS_DISK_COALESCE_GAP"))
        s.disk.coalesce_gap_bytes = parse_size("MARS_DISK_COALESCE_GAP", *v);
    if (s.disk.coalesce_gap_bytes % 512)
        throw std::invalid_argument("coalescing gap must be a multiple of 512");
    auto align_of = [&](const char* key) -> std::optional<size_t> {  // auto = 0; unset = nullopt
        auto v = get(key);
        if (!v)
            return std::nullopt;
        if (*v == "auto")
            return size_t(0);
        const size_t a = parse_size(key, *v);
        if (a < 512 || a > 4096 || (a & (a - 1)))
            throw std::invalid_argument(std::string(key) +
                                        " must be auto or a power of two in 512..4096");
        return a;
    };
    if (auto a = align_of("MARS_DIRECT_ALIGN"))
        s.disk.direct_align = *a;
    return s;
}

std::string settings::json() const {
    auto flag = [](bool b) {
        return b ? "true" : "false";
    };
    return fmt::format(
        R"({{"uring":{{"depth":{depth},"max_depth":{max_depth},"poll_budget":{poll_budget},)"
        R"("flags":{flags}}},)"
        R"("ivf":{{"reduce":{reduce},"range_docs":{range_docs},)"
        R"("scan_epilogue":{scan_epilogue},"regroup":{regroup},)"
        R"("scan_query_bits":{scan_query_bits},"scan_query_scale":{scan_query_scale},)"
        R"("fill_missing":{fill_missing},"reduce_workers":{reduce_workers},)"
        R"("reduce_passes":{reduce_passes},"reduce_state":{reduce_state},"dense_ids":{dense_ids},)"
        R"("cost_profile":{cost_profile},"stage1_diagnostics":{stage1_diagnostics}}},)"
        R"("partition":{{"io_workers":{io_workers},"coalesce_bytes":{coalesce_bytes},)"
        R"("gap_bytes":{gap_bytes},)"
        R"("fetch_barrier":{fetch_barrier},"fetch_trace":{fetch_trace}}},)"
        R"("refine":{{"backend":{refine_backend},"query_bits":{refine_query_bits}}},)"
        R"("rerank":{{"kernel":{rerank_kernel},"query_bits":{rerank_query_bits}}},)"
        R"("disk":{{"stream":{stream},"fetch_backend":{fetch_backend},)"
        R"("fetch_chunk":{fetch_chunk},"fetch_ahead":{fetch_ahead},)"
        R"("coalesce_reads":{coalesce_reads},"coalesce_gap_bytes":{coalesce_gap_bytes},)"
        R"("direct_align":{direct_align}}}}})",
        "depth"_a = opt(uring.depth),
        "max_depth"_a = opt(uring.max_depth),
        "poll_budget"_a = opt(uring.poll_budget),
        "flags"_a = opt(uring.flags),
        "reduce"_a = quote(ivf.reduce),
        "range_docs"_a = size_t(1) << ivf.range_shift,
        "scan_epilogue"_a = quote(ivf.scan_epilogue),
        "regroup"_a = quote(ivf.regroup),
        "scan_query_bits"_a = ivf.scan_query_bits,
        "scan_query_scale"_a = quote(ivf.scan_query_scale),
        "fill_missing"_a = flag(ivf.fill_missing),
        "reduce_workers"_a =
            ivf.reduce_workers ? std::to_string(ivf.reduce_workers) : quote("auto"),
        "reduce_passes"_a = ivf.reduce_passes,
        "reduce_state"_a = quote(ivf.reduce_state),
        "dense_ids"_a = quote(ivf.dense_ids),
        "cost_profile"_a = flag(ivf.cost_profile),
        "stage1_diagnostics"_a = flag(ivf.stage1_diagnostics),
        "io_workers"_a = partition.io_workers,
        "coalesce_bytes"_a = partition.coalesce_bytes,
        "gap_bytes"_a = partition.gap_bytes,
        "fetch_barrier"_a = flag(partition.fetch_barrier),
        "fetch_trace"_a = flag(partition.fetch_trace),
        "refine_backend"_a = quote(refine.backend),
        "refine_query_bits"_a = refine.query_bits,
        "rerank_kernel"_a = quote(rerank.kernel),
        "rerank_query_bits"_a = rerank.query_bits,
        "stream"_a = flag(disk.stream),
        "fetch_backend"_a = quote(disk.fetch_backend),
        "fetch_chunk"_a = disk.fetch_chunk,
        "fetch_ahead"_a = disk.fetch_ahead,
        "coalesce_reads"_a = flag(disk.coalesce_reads),
        "coalesce_gap_bytes"_a = disk.coalesce_gap_bytes,
        "direct_align"_a = disk.direct_align);
}

const std::vector<std::string>& settings::keys() {
    return all_keys;
}

}  // namespace mars
