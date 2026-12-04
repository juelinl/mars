#pragma once
// The per-bucket cost profile of the bucket-owned scan (ivf_settings::cost_profile).
#include <cstddef>
#include <vector>

namespace mars::search {
// One bucket's sample: the worker that scanned it (part), its place in the scan plan (ordinal),
// its ID (cid), its token count and the query tokens that visit it. Times in milliseconds:
// start_ms from the start of the scan, then getting the payload (materialize_ms) and scoring
// plus the local merge (compute_ms).
struct cluster_cost_sample {
    size_t part = 0, ordinal = 0, cid = 0, tokens = 0, owned_tokens = 0, visits = 0;
    double start_ms = 0, materialize_ms = 0, compute_ms = 0;
};

// The calling thread's samples of its last scan, one per bucket; each scan replaces them. Workers
// write distinct preallocated slots, and writing the trace out is not part of the timed search.
inline std::vector<cluster_cost_sample>& last_cluster_cost_trace() {
    thread_local std::vector<cluster_cost_sample> trace;
    return trace;
}
}  // namespace mars::search
