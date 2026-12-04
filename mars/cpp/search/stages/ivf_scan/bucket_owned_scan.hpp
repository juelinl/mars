#pragma once
// The bucket-owned scan of selection: the team's workers take whole buckets dynamically, score
// each bucket's IVF one-bit codes against every query token routed to it, keep per-worker partial
// results, and reduce them in parallel by document range into the candidates.
#include <array>
#include <functional>
#include <memory>
#include "search/stages/ivf_scan/candidates.hpp"
#include "storage/partition_prefetch.hpp"

namespace mars::exec {
class team;
}

namespace mars::search {
class ivf_tier;
struct direct_scan_diagnostics;

// One worker's counters, kept when bucket_scan_metrics::profile_workers is set.
struct bucket_worker_metrics {
    // Logical work, without padded SIMD lanes. Documents are deduplicated within each bucket only.
    size_t document_tokens = 0, token_pairs = 0, partition_documents = 0;
    // Entries the scan emitted, and unique (document, token) pairs at the range reduce.
    size_t emitted_pairs = 0, final_unique_pairs = 0;
    size_t buckets = 0, partial_rows = 0, final_input_rows = 0, final_documents = 0;
    // Roofline accounting: bucket payload bytes scanned, dense partial rows after compaction, and
    // rows read and written by the local leveled merges.
    size_t bucket_bytes = 0, scan_rows = 0, merge_rows_read = 0, merge_rows_written = 0;
    double materialize_ms = 0, score_ms = 0, local_merge_ms = 0;
    double scan_loop_ms = 0, scan_barrier_ms = 0, consolidate_ms = 0, final_merge_ms = 0;
};

// The scan's counters summed over the workers, plus the bucket read statistics.
struct bucket_scan_metrics {
    // Set by the caller to get per-worker profiles; off when serving.
    bool profile_workers = false;
    storage::partition_prefetch::counters partition_io;
    std::vector<bucket_worker_metrics> workers;
    size_t buckets = 0, partial_bytes = 0, peak_bucket_bytes = 0;
    double materialize_work_ms = 0, score_work_ms = 0, local_merge_work_ms = 0;
    double fetch_barrier_ms = 0;  // elapsed wait for all buckets; 0 when reads overlap the scan
    double range_plan_ms = 0;
    double token_join_ms = 0;  // elapsed cross-worker per-token consolidation (merge)
    // Summed worker time blocked on bucket reads with none completed (reads on the team).
    double inline_blocked_ms = 0;
    size_t reduce_row_bytes = 0;  // bytes per reduce input row (a document ID and a score)
    // Optional; called on the calling thread when the scan starts (0), the scan ends (1) and the
    // reduce ends (2). It is kept across the call.
    std::function<void(int)> phase_mark;
};

// What one bucket-owned scan computes: the k best of `docs` documents for 32 query tokens and
// their routes.
struct bucket_scan_query {
    const std::vector<std::vector<size_t>>& routes;  // each query token's buckets (32 tokens)
    const query_object* queries;
    size_t dim, docs, k;
    size_t batch;  // query tokens per tile: 1, 2 or 4
    // Prepared FastScan tables; the scan builds them when null.
    const kernels::query_lut_context* luts = nullptr;
};

// Where a scan reports: its timers, and optionally per-bucket diagnostics and counters.
struct bucket_scan_report {
    grouped_scan_timing& timing;
    direct_scan_diagnostics* diagnostics = nullptr;
    bucket_scan_metrics* metrics = nullptr;
};

// A team's reusable scan state: per-worker scratch, the bucket loader and queued bucket reads.
// One scan at a time uses it; it is not thread-safe except where noted.
class bucket_scan_workspace {
public:
    bucket_scan_workspace();
    ~bucket_scan_workspace();
    bucket_scan_workspace(const bucket_scan_workspace&) = delete;
    bucket_scan_workspace& operator=(const bucket_scan_workspace&) = delete;
    // IVF on SSD read by loader threads: starts fetching buckets while routing still produces
    // them. stream_submit is thread-safe. The next bucket_owned_candidates submits any routed
    // buckets not yet streamed and consumes the stream.
    void stream_begin(const ivf_tier&);
    void stream_submit(const std::vector<size_t>& clusters);
    // Abandons an open stream; outstanding reads drain.
    void stream_cancel();
    // Cross-query pipeline: queues the reads of the buckets of `routes`, in scan-plan order,
    // without waiting. bucket_owned_candidates consumes the oldest queued reads, which must be for
    // its routes, instead of reading. At most two may be queued. Only for IVF on SSD read on the
    // team's rings (MARS_FETCH_BACKEND inline, stream or cross).
    void submit_bucket_reads(const exec::team&,
                             const ivf_tier&,
                             const std::vector<std::vector<size_t>>& routes);

private:
    struct impl;
    std::unique_ptr<impl> state_;
    friend std::vector<grouped_candidate> bucket_owned_candidates(const exec::team&,
                                                                  const ivf_tier&,
                                                                  const bucket_scan_query&,
                                                                  bucket_scan_workspace&,
                                                                  const bucket_scan_report&);
};

// The team's workspace for bucket-owned scans in the search path, so that routing can open a
// stream the following scan consumes.
bucket_scan_workspace& team_bucket_workspace(const exec::team&);
// The k best candidates, best first. The team's workers (at most 32) take buckets dynamically and
// keep per-worker partial results; a parallel reduce then sums each document's per-token maxima
// (MARS_IVF_REDUCE: partitioned, merge or dense).
std::vector<grouped_candidate> bucket_owned_candidates(const exec::team&,
                                                       const ivf_tier&,
                                                       const bucket_scan_query&,
                                                       bucket_scan_workspace&,
                                                       const bucket_scan_report&);
}  // namespace mars::search
