// The library's log sink (core/log.hpp).
#include "core/log.hpp"

namespace mars {
namespace {
log_sink& sink() {
    static log_sink current;
    return current;
}
}  // namespace

void set_log_sink(log_sink new_sink) {
    sink() = std::move(new_sink);
}

bool log_enabled() {
    return bool(sink());
}

void log_message(log_level level, std::string_view line) {
    if (const log_sink& current = sink())
        current(level, line);
}
}  // namespace mars
