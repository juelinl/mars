// Device settings (config/settings.hpp) against expected values: defaults, values from a
// settings file and from KEY=VALUE pairs, validation, and rejection of unknown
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
using mars::device_settings;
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

device_settings with(const char* key, const char* value) {
    return device_settings::from_values({{key, value}});
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        auto s = device_settings::from_values({});
        check(s.disk.stream && !s.uring.depth, "defaults");
        check(s.json().front() == '{' && s.json().back() == '}', "json object");
        // The environment is ignored.
        setenv("MARS_DISK_STREAM", "0", 1);
        check(device_settings::from_values({}).disk.stream, "environment ignored");
        unsetenv("MARS_DISK_STREAM");
        fails([] { with("MARS_IVF_REDUCE", "merge"); }, "removed reduce key");
        fails([] { with("MARS_FETCH_BACKEND", "pread"); }, "removed fetch modes");
        fails([] { with("MARS_IVF_PARTITION_IO_WORKERS", "4"); }, "removed IVF loader threads");
        // Profiles reject any key that is not a setting.
        fails([] { with("MARS_IVF_FETCH_BARRIER", "1"); }, "fixed default in values");
        fails([] { with("MARS_URING_SPIN_US", "5"); }, "removed io_uring knob");
        fails([] { with("MARS_URING_RINGS", "2"); }, "removed loader rings");
        fails([] { with("MARS_FLAT_DIRECT_ALIGN", "512"); }, "removed per-tier override");
        fails([] { with("MARS_REFINE_QUERY_BITS", "16"); }, "removed refine query bits key");
        fails([] { with("MARS_RERANK_QUERY_BITS", "8"); }, "removed rerank query bits key");
        fails([] { with("MARS_IVF_QUERY_SCALE", "token"); }, "removed query scale key");
        // The kernels are chosen by mars_search --kernels (search::engine_config), not a profile.
        fails([] { with("MARS_REFINE_BACKEND", "lut"); }, "kernel key in a profile");
        fails([] { with("MARS_RERANK_KERNEL", "blocked"); }, "kernel key in a profile");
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
        s = device_settings::from_values(device_settings::read_file(path));
        check(s.uring.poll_budget == size_t(4) && s.uring.depth == size_t(64) && !s.disk.stream,
              "settings file values");
        {
            std::ofstream f(path);
            f << "MARS_NOT_A_SETTING=1\n";
        }
        fails([&] { device_settings::read_file(path); }, "unknown file key");
        {
            std::ofstream f(path);
            f << "no equals sign\n";
        }
        fails([&] { device_settings::read_file(path); }, "malformed file line");
        std::remove(path);
        mars::print_line("device settings: defaults, values, files and validation pass");
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
