#pragma once
// The leaf-owned scan as the search path calls it: candidates out, timers into the profile.
#include <array>
#include <exception>
#include <mutex>
#include "search/ivf_store.hpp"
#include "search/stages/ivf_scan/candidates.hpp"
#include "search/stages/ivf_scan/leaf_cost_profile.hpp"
#include "search/stages/ivf_scan/leaf_owned_scan.hpp"
#include "search/stages/ivf_scan/scan_plan.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
#include "search/stages/ivf_scan/shared_leaf_view.hpp"

namespace mars::search {
// Optional diagnostics of the leaf scan: the per-leaf cost profile (ivf_scan_settings::cost_profile)
// and the scratch size (ivf_scan_settings::stage1_diagnostics).
struct direct_scan_diagnostics {
    bool leaf_profile = false;
    std::vector<leaf_cost_sample> leaves;
    size_t scratch_capacity_bytes = 0;  // partial-score capacity after the scan
};

// Runs the leaf-owned scan over the routed leaves: appends the k best documents to `ids`, best
// first, and writes the scan and reduce timers and the leaf read counters into the profile.
void rank_direct_leaf_routes(const exec::team&,
                             const ivf_store&,
                             const leaf_scan_query&,
                             std::vector<size_t>& ids,
                             search_profile&);
}  // namespace mars::search
