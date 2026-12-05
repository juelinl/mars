#pragma once
// The device settings: how the SSD tiers are read (io_uring rings and read sizing), with their
// defaults and validation, in one place. mars_search builds them from a device profile
// (from_values: MARS_* KEY=VALUE pairs, e.g. a profile file); tests build them in code or from
// KEY=VALUE arguments. Each field names its MARS_* key. Everything else a search is loaded with
// lives in search::engine_config (search/config.hpp). The environment is not read.
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace mars {

// io_uring rings of the SSD reads (io/uring_reader.hpp, io/fetch_worker.hpp).
struct uring_settings {
    // The defaults of depth and max_depth (see slot_limit in io/fetch_worker.hpp).
    static constexpr size_t kDefaultDepth = 256, kDefaultMaxDepth = 512;
    // Unset values keep the calling component's base options.
    std::optional<size_t>
        depth;  // MARS_URING_DEPTH: reads a stage keeps in flight at least (default 256)
    // MARS_URING_MAX_DEPTH: most reads a stage keeps in flight (default 512, at most 4096); the
    // rest are sent as its reads complete.
    std::optional<size_t> max_depth;
    // MARS_URING_POLL_BUDGET: with iopoll, most reads a worker keeps at the device across its
    // rings (default 48). A polled read releases its device tag only when its ring is polled, so a
    // worker that blocks in submission for want of a free tag would wait forever. The default
    // keeps two workers that share a poll queue within its tags.
    std::optional<size_t> poll_budget;
    std::optional<std::string> flags;  // MARS_URING_FLAGS (parsed by io::parse_uring_flags)
};

// How the SSD tiers are read (io/fetch.hpp).
struct disk_settings {
    // MARS_DISK_STREAM: consume records as their reads complete, overlapping reads with compute.
    bool stream = true;
    // MARS_DISK_COALESCE: merge reads whose pages touch into one read. It
    // pays off when the placement puts a query's documents together.
    bool coalesce_reads = true;
    // MARS_DISK_COALESCE_GAP: with coalescing, also merge reads at most this many bytes apart,
    // reading the gap (a multiple of 512; 0 = touching reads only).
    size_t coalesce_gap_bytes = 0;
    // MARS_DIRECT_ALIGN: the granularity of O_DIRECT tier reads, auto (0: the file's direct-I/O
    // alignment, e.g. 512 on drives with 512-byte sectors, else 4096) or a power of two in
    // 512 .. 4096. Reads cover the records rounded out to it.
    size_t direct_align = 0;
};

struct device_settings {
    uring_settings uring;
    disk_settings disk;

    // The defaults overridden by the given MARS_* values; unknown keys throw.
    static device_settings from_values(const std::map<std::string, std::string>& values);
    // A file of MARS_* KEY=VALUE lines (# starts a comment); unknown keys throw.
    static std::map<std::string, std::string> read_file(const std::string& path);
    // Every setting with its effective value, as one JSON object.
    std::string json() const;

private:
    static device_settings parse(const std::map<std::string, std::string>& values);
};

// A device profile's MARS_* values by name: "auto" (an AWS i7i instance if the machine is one,
// else generic), "i7i", "generic" or a profile file. `resolved` gets the name used.
std::map<std::string, std::string> device_profile(const std::string& device, std::string& resolved);
}  // namespace mars
