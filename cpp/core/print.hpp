#pragma once
// The programs' printed lines, formatted with {fmt} templates whose fields are named arguments:
//
//     using namespace fmt::literals;
//     print_tagged("RUN", "mode={mode} qps={qps:g}", "mode"_a = mode, "qps"_a = qps);
//
// prints "[RUN] mode=lanes qps=1234.5". Each function writes the whole line and its newline in
// one call and flushes, so lines from several threads do not interleave and every line is out
// before the next step starts. Stream conventions carry over: a double streamed with default
// flags is {:g}, std::fixed with setprecision(n) is {:.nf}, and a bool streamed as 1/0 is an
// int.
#include <fmt/format.h>
#include <cstdio>
#include <iterator>
#include <string_view>
#include <utility>
#include "mars/log.hpp"  // log_level

namespace mars {
namespace detail {
inline void write_line(std::FILE* to, const fmt::memory_buffer& line) {
    std::fwrite(line.data(), 1, line.size(), to);
    std::fflush(to);
}
}  // namespace detail

// "[TAG] text" on stdout: the summary lines of a run ([RUN], [DISK], [LOAD], ...).
template <typename... T>
void print_tagged(std::string_view tag, fmt::format_string<T...> text, T&&... args) {
    fmt::memory_buffer line;
    fmt::format_to(std::back_inserter(line), "[{}] ", tag);
    fmt::format_to(std::back_inserter(line), text, std::forward<T>(args)...);
    line.push_back('\n');
    detail::write_line(stdout, line);
}

// A line on stdout without a tag: JSON rows, progress lines (">>> ...") and reports.
template <typename... T>
void print_line(fmt::format_string<T...> text, T&&... args) {
    fmt::memory_buffer line;
    fmt::format_to(std::back_inserter(line), text, std::forward<T>(args)...);
    line.push_back('\n');
    detail::write_line(stdout, line);
}

// A line on stderr: errors, warnings and the build tools' progress.
template <typename... T>
void print_stderr(fmt::format_string<T...> text, T&&... args) {
    fmt::memory_buffer line;
    fmt::format_to(std::back_inserter(line), text, std::forward<T>(args)...);
    line.push_back('\n');
    detail::write_line(stderr, line);
}

// The programs' log sink (core/log.hpp): info lines on stdout, progress and warning lines on
// stderr. Each program's main sets it: set_log_sink(print_log).
inline void print_log(log_level level, std::string_view text) {
    fmt::memory_buffer line;
    line.append(text);
    line.push_back('\n');
    detail::write_line(level == log_level::kInfo ? stdout : stderr, line);
}
}  // namespace mars
