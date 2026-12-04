// Library settings (config/settings.hpp) against expected values: defaults, values from a
// settings file and from KEY=VALUE pairs, validation, the reduce choice, and rejection of unknown
// keys. The environment is not read: a MARS_* variable changes nothing.
#include "config/settings.hpp"
#include <fmt/format.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include "core/print.hpp"
using mars::settings;
using namespace fmt::literals;

namespace mars::test {

void check(bool x, const char* what) {
    if (!x)
        throw std::runtime_error(what);
}

template <class F>
void fails(F f, const char* what) {
    bool failed = false;
    try {
        f();
    } catch (const std::invalid_argument&) {
        failed = true;
    }
    check(failed, what);
}

settings with(const char* key, const char* value) {
    return settings::from_values({{key, value}});
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        auto s = settings::from_values({});
        check(s.disk.stream && s.rerank.kernel == "blocked" && s.disk.fetch_backend == "inline" &&
                  !s.uring.depth,
              "defaults");
        check(s.ivf.reduce == "partitioned" && s.ivf.partitioned(),
              "default reduce is partitioned");
        check(s.ivf.range_shift == 16, "range shift default");
        check(s.json().front() == '{' && s.json().back() == '}', "json object");
        // The environment is ignored.
        setenv("MARS_DISK_STREAM", "0", 1);
        check(settings::from_values({}).disk.stream, "environment ignored");
        unsetenv("MARS_DISK_STREAM");
        check(with("MARS_IVF_REDUCE", "merge").ivf.reduce == "merge", "merge");
        fails([] { with("MARS_IVF_REDUCE", "partition"); }, "removed reduce");
        fails([] { with("MARS_IVF_REDUCE", "nope"); }, "unknown reduce");
        // One fetch back end serves every tier.
        check(with("MARS_FETCH_BACKEND", "pread").disk.fetch_backend == "pread", "fetch backend");
        fails([] { with("MARS_FETCH_BACKEND", "loader"); }, "loader removed");
        // Profiles reject any key that is not a setting.
        fails([] { with("MARS_IVF_FETCH_BARRIER", "1"); }, "fixed default in values");
        fails([] { with("MARS_URING_SPIN_US", "5"); }, "removed io_uring knob");
        fails([] { with("MARS_URING_RINGS", "2"); }, "removed loader rings");
        fails([] { with("MARS_FLAT_DIRECT_ALIGN", "512"); }, "removed per-tier override");
        check(settings::from_values(
                  {{"MARS_REFINE_QUERY_BITS", "16"}, {"MARS_RERANK_QUERY_BITS", "8"}})
                      .refine.query_bits == 16,
              "query bits are profile keys");
        check(with("MARS_IVF_QUERY_SCALE", "token").ivf.scan_query_scale == "token",
              "query scale is a profile key");
        fails([] { with("MARS_IVF_QUERY_SCALE", "doc"); }, "query scale is query or token");
        // Validation of values and ranges.
        fails([] { with("MARS_DISK_STREAM", "yes"); }, "stream flag");
        fails([] { with("MARS_DIRECT_ALIGN", "100"); }, "alignment range");
        fails([] { with("MARS_DISK_COALESCE_GAP", "100"); }, "coalescing gap multiple");
        // A settings file (a device profile).
        char path[] = "/tmp/mars-settings-XXXXXX";
        const int fd = mkstemp(path);
        check(fd >= 0, "temp file");
        close(fd);
        {
            std::ofstream f(path);
            f << "# machine profile\nMARS_URING_POLL_BUDGET = 4\nMARS_URING_DEPTH=64\n"
                 "MARS_DISK_STREAM=0\n";
        }
        s = settings::from_values(settings::read_file(path));
        check(s.uring.poll_budget == size_t(4) && s.uring.depth == size_t(64) && !s.disk.stream,
              "settings file values");
        {
            std::ofstream f(path);
            f << "MARS_NOT_A_SETTING=1\n";
        }
        fails([&] { settings::read_file(path); }, "unknown file key");
        {
            std::ofstream f(path);
            f << "no equals sign\n";
        }
        fails([&] { settings::read_file(path); }, "malformed file line");
        std::remove(path);
        mars::print_line("settings: defaults, values, files and validation pass");
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
