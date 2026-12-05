#pragma once
// The leaf-owned scan of selection: the team's workers take whole leaves dynamically, score
// each leaf's IVF one-bit codes against every query token routed to it, keep per-worker partial
// results, and reduce them in parallel by document range into the candidates.
#include <array>
#include <functional>
#include <memory>
#include "search/stages/ivf_scan/candidates.hpp"

namespace mars::exec {
class team;
}

namespace mars::search {
class ivf_store;
struct direct_scan_diagnostics;

// One worker's counters, kept when leaf_scan_metrics::profile_workers is set.
struct leaf_worker_metrics {
    // Logical work, without padded SIMD lanes. Documents are deduplicated within each leaf only.
    size_t document_tokens = 0, token_pairs = 0, partition_documents = 0;
    // Entries the scan emitted, and unique (document, token) pairs at the range reduce.
    size_t emitted_pairs = 0, final_unique_pairs = 0;
    size_t leaves = 0, partial_rows = 0, final_input_rows = 0, final_documents = 0;
    // Roofline accounting: leaf payload bytes scanned, dense partial rows after compaction, and
    // rows read and written by the local leveled merges.
    size_t leaf_bytes = 0, scan_rows = 0, merge_rows_read = 0, merge_rows_written = 0;
    double materialize_ms = 0, score_ms = 0, local_merge_ms = 0;
    double scan_loop_ms = 0, scan_barrier_ms = 0, consolidate_ms = 0, final_merge_ms = 0;
};

// The scan's counters summed over the workers, plus the leaf read statistics.
struct leaf_scan_metrics {
    // Set by the caller to get per-worker profiles; off when serving.
    bool profile_workers = false;
    std::vector<leaf_worker_metrics> workers;
    size_t leaves = 0, partial_bytes = 0;
    size_t reads = 0, read_bytes = 0;  // leaf reads from SSD (after coalescing)
    double materialize_work_ms = 0, score_work_ms = 0, local_merge_work_ms = 0;
    double range_plan_ms = 0;
    // Summed worker time blocked on leaf reads with none completed (reads on the team).
    double inline_blocked_ms = 0;
    size_t reduce_row_bytes = 0;  // bytes per reduce input row (a document ID and a score)
    // Optional; called on the calling thread when the scan starts (0), the scan ends (1) and the
    // reduce ends (2). It is kept across the call.
    std::function<void(int)> phase_mark;
};

// What one leaf-owned scan computes: the k best of `docs` documents for 32 query tokens and
// their routes.
struct leaf_scan_query {
    const std::vector<std::vector<size_t>>& routes;  // each query token's leaves (32 tokens)
    const query_object* queries;
    size_t dim, docs, k;
    size_t batch;  // query tokens per tile: 1, 2 or 4
};

// Where a scan reports: its timers, and optionally per-leaf diagnostics and counters.
struct leaf_scan_report {
    grouped_scan_timing& timing;
    direct_scan_diagnostics* diagnostics = nullptr;
    leaf_scan_metrics* metrics = nullptr;
};

// A team's reusable scan state: per-worker scratch. One scan at a time uses it.
class leaf_scan_workspace {
public:
    leaf_scan_workspace();
    ~leaf_scan_workspace();
    leaf_scan_workspace(const leaf_scan_workspace&) = delete;
    leaf_scan_workspace& operator=(const leaf_scan_workspace&) = delete;

private:
    struct impl;
    std::unique_ptr<impl> state_;
    friend std::vector<grouped_candidate> leaf_owned_candidates(const exec::team&,
                                                                const ivf_store&,
                                                                const leaf_scan_query&,
                                                                leaf_scan_workspace&,
                                                                const leaf_scan_report&);
};

// The team's workspace for leaf-owned scans in the search path.
leaf_scan_workspace& team_leaf_workspace(const exec::team&);
// The k best candidates, best first. The team's workers (at most 32) take leaves dynamically and
// append their kept matches to per-(document range, query token) bins; the partitioned reduction
// then sums each document's per-token maxima (with the missing-token fill) range by range.
std::vector<grouped_candidate> leaf_owned_candidates(const exec::team&,
                                                     const ivf_store&,
                                                     const leaf_scan_query&,
                                                     leaf_scan_workspace&,
                                                     const leaf_scan_report&);
}  // namespace mars::search
