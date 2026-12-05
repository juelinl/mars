#include "io/load_steps.hpp"
#include <fmt/format.h>
#include <iterator>
#include <mutex>

namespace mars::io {
using namespace fmt::literals;

namespace {
std::mutex steps_mutex;
std::vector<load_step> steps;
}  // namespace

void note_load_step(std::string name, double ms, uint64_t bytes) {
    std::lock_guard<std::mutex> lock(steps_mutex);
    steps.push_back({std::move(name), ms, bytes});
}

std::vector<load_step> load_steps() {
    std::lock_guard<std::mutex> lock(steps_mutex);
    return steps;
}

std::string describe_load_steps() {
    std::string out;
    for (const auto& s : load_steps()) {
        if (!out.empty())
            out += ' ';
        if (s.bytes)
            fmt::format_to(std::back_inserter(out),
                           "{name}={ms:.0f}@{gb:.2f}GB",
                           "name"_a = s.name,
                           "ms"_a = s.ms,
                           "gb"_a = double(s.bytes) / 1e9);
        else
            fmt::format_to(
                std::back_inserter(out), "{name}={ms:.0f}", "name"_a = s.name, "ms"_a = s.ms);
    }
    return out;
}
}  // namespace mars::io
