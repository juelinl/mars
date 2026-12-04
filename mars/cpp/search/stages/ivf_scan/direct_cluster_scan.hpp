#pragma once
// The bucket-owned scan as the search path calls it: candidates out, timers into the profile.
#include <array>
#include <exception>
#include <mutex>
#include "kernels/scan/bucket_tile_avx512.hpp"
#include "search/ivf_tier.hpp"
#include "search/stages/ivf_scan/bucket_owned_scan.hpp"
#include "search/stages/ivf_scan/candidates.hpp"
#include "search/stages/ivf_scan/cluster_cost_profile.hpp"
#include "search/stages/ivf_scan/scan_plan.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
#include "search/stages/ivf_scan/shared_cluster_materialization.hpp"

namespace mars::search {
// Optional diagnostics of the bucket scan: the per-bucket cost profile (ivf_settings::cost_profile)
// and the scratch size (ivf_settings::stage1_diagnostics).
struct direct_scan_diagnostics {
    bool cluster_profile = false;
    std::vector<cluster_cost_sample> clusters;
    size_t scratch_capacity_bytes = 0;  // partial-score capacity after the scan
};

// Runs the bucket-owned scan over the routed buckets: appends the k best documents to `ids`, best
// first, and writes the scan and reduce timers and the bucket read counters into the profile.
void rank_direct_cluster_routes(const exec::team&,
                                const ivf_tier&,
                                const bucket_scan_query&,
                                search::ivf_scan_variant,
                                std::vector<size_t>& ids,
                                search_profile&);
}  // namespace mars::search
