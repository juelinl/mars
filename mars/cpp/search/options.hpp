#pragma once
// Search options common to every placement: the IVF scan's form and profiling.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mars::search {
// The IVF scan's form. cluster_compact: the bucket-owned scan (32-token queries; see
// stages/ivf_scan/bucket_owned_scan.hpp). grouped: the per-token scan, which scan_candidates
// rejects; it remains the value of an unconfigured search.
enum class ivf_scan_variant : uint8_t {
    grouped,
    cluster_compact
};

struct options {
    // The number of scoring workers reported with each query (the team does the work).
    size_t concurrency = 2;
    // Detailed timing. Per-worker elapsed counters overlap, so they do not add up to wall time.
    bool profile = false;
};
}  // namespace mars::search
