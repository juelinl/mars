// The open loop's arrival schedule (search::continuous_arrivals, mars_search --arrival-qps with
// --arrival-window-s): seeded and reproducible, nondecreasing, inside the window, and about
// qps x window arrivals with exponential gaps of mean 1000 / qps ms.
#include <cmath>
#include <stdexcept>
#include "core/print.hpp"
#include "search/schedule/schedule.hpp"

namespace mars::test {

void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(std::string("open_loop assertion: ") + what);
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    const double qps = 1500, window_ms = 80000;
    const auto a = mars::search::continuous_arrivals(qps, window_ms, 1);
    const auto b = mars::search::continuous_arrivals(qps, window_ms, 1);
    const auto c = mars::search::continuous_arrivals(qps, window_ms, 2);
    check(a == b, "same seed, same schedule");
    check(a != c, "another seed, another schedule");
    check(!a.empty() && a.front() == 0, "the first arrival at the window's start");
    for (size_t i = 1; i < a.size(); ++i)
        check(a[i] >= a[i - 1], "nondecreasing");
    check(a.back() < window_ms, "inside the window");
    // Poisson count: mean and variance qps x window; allow five standard deviations.
    const double n = qps * window_ms / 1000;
    check(std::abs(double(a.size()) - n) < 5 * std::sqrt(n), "about qps x window arrivals");
    double gap = 0;
    for (size_t i = 1; i < a.size(); ++i)
        gap += a[i] - a[i - 1];
    gap /= double(a.size() - 1);
    check(std::abs(gap - 1000 / qps) < 0.02 * 1000 / qps, "mean gap 1000 / qps ms");
    mars::print_line("open_loop: {n} arrivals, mean gap {gap:.4f} ms: ok",
                     fmt::arg("n", a.size()),
                     fmt::arg("gap", gap));
    return 0;
}
