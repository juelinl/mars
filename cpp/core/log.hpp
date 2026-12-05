#pragma once
// The library's messages: what a load placed in DRAM, build progress, diagnostics. The library
// prints nothing itself: it hands each line to the log sink. The programs set a sink that prints
// info lines on stdout and progress and warning lines on stderr (core/print.hpp, print_log); with
// no sink set, lines are dropped and not even formatted.
//
//     using namespace fmt::literals;
//     log_info(">>> Flat resident: {bytes} bytes", "bytes"_a = bytes);
//
// Set the sink before the library runs (it is read from many threads, without a lock).
#include <fmt/format.h>
#include <iterator>
#include <string_view>
#include <utility>
#include "mars/log.hpp"  // log_level, log_sink, set_log_sink

namespace mars {
bool log_enabled();

void log_message(log_level level, std::string_view line);

namespace detail {
template <typename... T>
void log_formatted(log_level level, fmt::format_string<T...> text, T&&... args) {
    if (!log_enabled())
        return;
    fmt::memory_buffer line;
    fmt::format_to(std::back_inserter(line), text, std::forward<T>(args)...);
    log_message(level, std::string_view(line.data(), line.size()));
}
}  // namespace detail

template <typename... T>
void log_info(fmt::format_string<T...> text, T&&... args) {
    detail::log_formatted(log_level::kInfo, text, std::forward<T>(args)...);
}

template <typename... T>
void log_progress(fmt::format_string<T...> text, T&&... args) {
    detail::log_formatted(log_level::kProgress, text, std::forward<T>(args)...);
}

template <typename... T>
void log_warning(fmt::format_string<T...> text, T&&... args) {
    detail::log_formatted(log_level::kWarning, text, std::forward<T>(args)...);
}
}  // namespace mars
