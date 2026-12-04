#include "search/stages/ivf_scan/scan_plan.hpp"
#include <algorithm>
#include <array>

namespace mars::search {
namespace {
// Stable LSD radix sort of the visits by bucket ID, 11 bits per pass. Visits arrive in token
// order, so the result is ordered by (bucket, token) as sorting the pairs would be, at a lower
// cost than std::sort for the few thousand visits of a query.
void sort_by_bucket(std::vector<std::pair<size_t, size_t>>& visits) {
    size_t top = 0;
    for (const auto& v : visits)
        top = std::max(top, v.first);
    std::vector<std::pair<size_t, size_t>> other(visits.size());
    constexpr unsigned bits = 11;
    constexpr size_t radix = size_t(1) << bits;
    for (unsigned shift = 0; shift < 64 && (top >> shift); shift += bits) {
        std::array<size_t, radix + 1> start{};
        for (const auto& v : visits)
            ++start[((v.first >> shift) & (radix - 1)) + 1];
        for (size_t d = 0; d < radix; ++d)
            start[d + 1] += start[d];
        for (const auto& v : visits)
            other[start[(v.first >> shift) & (radix - 1)]++] = v;
        visits.swap(other);
    }
}
}  // namespace

ivf_scan_plan make_ivf_scan_plan(const std::vector<std::vector<size_t>>& routes, bool token_major) {
    ivf_scan_plan plan;
    size_t total = 0;
    for (const auto& route : routes)
        total += route.size();
    plan.visits.reserve(total);
    for (size_t q = 0; q < routes.size(); ++q)
        for (size_t cid : routes[q])
            plan.visits.emplace_back(cid, q);
    if (!token_major)
        sort_by_bucket(plan.visits);
    for (size_t i = 0; i < plan.visits.size();) {
        size_t end = i + 1;
        if (!token_major)
            while (end < plan.visits.size() && plan.visits[end].first == plan.visits[i].first)
                ++end;
        plan.groups.push_back({plan.visits[i].first, i, end});
        i = end;
    }
    return plan;
}
}  // namespace mars::search
