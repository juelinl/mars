#pragma once
// MARS prints nothing. Its messages (what a load placed in DRAM, build progress) go to a log sink,
// which is empty by default.
//
//     mars::set_log_sink([](mars::log_level level, std::string_view line) {
//         std::fprintf(stderr, "%.*s\n", int(line.size()), line.data());
//     });
#include <functional>
#include <string_view>
#include "mars/version.hpp"

namespace mars {
enum class log_level {
    kInfo,      // facts about a load or a run
    kProgress,  // build and load progress, diagnostics
    kWarning,
};

// Receives one line, without its newline. It may be called from several threads, but never for
// two lines at once from one call into MARS.
using log_sink = std::function<void(log_level, std::string_view)>;

// Replaces the sink; an empty function drops every line. Set it before using MARS: the sink is
// read without a lock.
MARS_API void set_log_sink(log_sink sink);
}  // namespace mars
