#pragma once
// The scan plan: routing's (leaf, query token) visits grouped by leaf, so each leaf is read
// and scanned once for all the query tokens routed to it. It depends on routing only, not on
// storage, scoring or document ownership.
#include <cstddef>
#include <utility>
#include <vector>

namespace mars::search {
// One leaf's visits: plan.visits[begin, end) all have leaf `leaf`.
struct ivf_scan_group {
    size_t leaf, begin, end;
};

struct ivf_scan_plan {
    std::vector<std::pair<size_t, size_t>> visits;  // leaf ID, query-token ID
    std::vector<ivf_scan_group> groups;
};

// Builds the plan from each query token's routed leaves. Visits are ordered by (leaf, token);
// token_major keeps them in token order instead, one group per visit.
ivf_scan_plan make_ivf_scan_plan(const std::vector<std::vector<size_t>>& routes,
                                 bool token_major = false);
}  // namespace mars::search
