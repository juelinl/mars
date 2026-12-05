// Parsing and validation of the device settings (config/settings.hpp).
#include "config/settings.hpp"
#include <fmt/format.h>
#include <unistd.h>
#include <algorithm>
#include <fstream>
#include <map>
#include <stdexcept>

namespace mars {
using namespace fmt::literals;

namespace {
// The keys a device profile (mars_search --device) may hold.
const std::vector<std::string> kAllKeys = {
    "MARS_URING_DEPTH",
    "MARS_URING_MAX_DEPTH",
    "MARS_URING_POLL_BUDGET",
    "MARS_URING_FLAGS",
    "MARS_DISK_COALESCE_GAP",
    "MARS_DIRECT_ALIGN",
    "MARS_DISK_STREAM",
    "MARS_DISK_COALESCE",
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
        if (std::find(kAllKeys.begin(), kAllKeys.end(), key) == kAllKeys.end())
            throw std::invalid_argument(std::string(what) + ": unknown device setting " + key);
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

device_settings device_settings::from_values(const std::map<std::string, std::string>& values) {
    check_keys(values, "device settings");
    return parse(values);
}

std::map<std::string, std::string> device_settings::read_file(const std::string& path) {
    auto values = read_values(path, "settings file");
    check_keys(values, path.c_str());
    return values;
}

device_settings device_settings::parse(const std::map<std::string, std::string>& values) {
    device_settings s;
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
    // SSD reads
    if (auto v = get("MARS_DISK_STREAM"))
        s.disk.stream = parse_flag("MARS_DISK_STREAM", *v);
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

std::string device_settings::json() const {
    auto flag = [](bool b) {
        return b ? "true" : "false";
    };
    return fmt::format(
        R"({{"uring":{{"depth":{depth},"max_depth":{max_depth},"poll_budget":{poll_budget},)"
        R"("flags":{flags}}},)"
        R"("disk":{{"stream":{stream},)"
        R"("coalesce_reads":{coalesce_reads},"coalesce_gap_bytes":{coalesce_gap_bytes},)"
        R"("direct_align":{direct_align}}}}})",
        "depth"_a = opt(uring.depth),
        "max_depth"_a = opt(uring.max_depth),
        "poll_budget"_a = opt(uring.poll_budget),
        "flags"_a = opt(uring.flags),
        "stream"_a = flag(disk.stream),
        "coalesce_reads"_a = flag(disk.coalesce_reads),
        "coalesce_gap_bytes"_a = disk.coalesce_gap_bytes,
        "direct_align"_a = disk.direct_align);
}

std::map<std::string, std::string> device_profile(const std::string& device,
                                                  std::string& resolved) {
    std::string name = device;
    if (name == "auto") {
        std::ifstream product("/sys/devices/virtual/dmi/id/product_name");
        std::string model;
        std::getline(product, model);
        name = model.rfind("i7i.", 0) == 0 ? "i7i" : "generic";
    }
    resolved = name;
    // AWS i7i instance store. Its drives have 4 KiB physical sectors, so reads are 4 KiB aligned
    // (reads at 512-byte offsets are slower), and only touching reads are merged (reading through
    // a gap costs more than it saves). Registered files and read buffers save the per-read file
    // lookup and page pinning; a buffer the kernel refuses to register falls back to ordinary
    // reads.
    if (name == "i7i")
        return {{"MARS_DIRECT_ALIGN", "4096"},
                {"MARS_DISK_COALESCE_GAP", "0"},
                {"MARS_URING_FLAGS", "fixed_file,fixed_buffers"}};
    // Read granularity from the file system (statx); touching reads merged.
    if (name == "generic")
        return {};
    if (access(name.c_str(), R_OK))
        throw std::invalid_argument("the device must be auto, i7i, generic or a readable file: " +
                                    name);
    return device_settings::read_file(name);
}

}  // namespace mars
