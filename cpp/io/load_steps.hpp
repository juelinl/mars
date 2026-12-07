#pragma once
// Where a bundle load's time goes: named steps with their wall milliseconds and the bytes they
// produced, recorded in the order they finish. mars_search prints them as its [LOAD-STEPS] line
// after [LOAD]. Process-wide and thread-safe.
#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace mars::io {
struct load_step {
    std::string name;
    double ms = 0;
    uint64_t bytes = 0;  // 0: not a read or a build of a buffer
};

void note_load_step(std::string name, double ms, uint64_t bytes = 0);
std::vector<load_step> load_steps();
// Every step as "name=ms", or "name=ms@GB" when it has bytes, separated by spaces.
std::string describe_load_steps();

// Records a step from construction to stop() (or destruction).
class load_timer {
public:
    explicit load_timer(std::string name, uint64_t bytes = 0)
        : name_(std::move(name)), bytes_(bytes), start_(std::chrono::steady_clock::now()) {}

    ~load_timer() { stop(); }

    load_timer(const load_timer&) = delete;
    load_timer& operator=(const load_timer&) = delete;

    void stop() {
        if (done_)
            return;
        done_ = true;
        note_load_step(
            name_,
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_)
                .count(),
            bytes_);
    }

private:
    std::string name_;
    uint64_t bytes_;
    std::chrono::steady_clock::time_point start_;
    bool done_ = false;
};
}  // namespace mars::io
