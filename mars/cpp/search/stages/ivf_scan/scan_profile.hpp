#pragma once
// Timers and traces of routing and selection (the IVF scan and the reduction), copied into the
// query trace by search.cpp. The stage1_ prefix marks selection.
#include <cstddef>
#include <vector>

namespace mars::search {
// *_ms fields are elapsed milliseconds; *_work_ms fields are summed over the workers, so they
// overlap in time and do not add up to the elapsed stages.
struct search_profile {
    bool route_only = false;
    std::vector<std::vector<size_t>> cluster_routes;
    double query_setup_ms = 0.0;
    double stage1_probe_ms = 0.0;
    double stage1_prepare_ms = 0.0;
    double stage1_scan_ms = 0.0;
    double stage1_lut_work_ms = 0.0;
    double stage1_scan_work_ms = 0.0;
    // Parts of stage1_scan_work_ms: the scan kernels and the regroup of their output.
    double stage1_score_work_ms = 0.0, stage1_regroup_work_ms = 0.0;
    double stage1_sorted_merge_work_ms = 0.0;
    double stage1_reduce_ms = 0.0;
    double stage1_reduce_merge_ms = 0.0;
    double stage1_reduce_within_query_merge_ms = 0.0;
    double stage1_reduce_cross_query_merge_ms = 0.0;
    double stage1_reduce_sort_ms = 0.0;
    double stage1_reduce_serial_setup_ms = 0.0;
    double stage1_reduce_partition_accumulate_work_ms = 0.0;
    double stage1_reduce_partition_sort_work_ms = 0.0;
    double stage1_cleanup_ms = 0.0;
    size_t stage1_reads = 0, stage1_read_bytes = 0;  // bucket reads from SSD
    double stage1_blocked_ms = 0;  // summed worker time idle while waiting for bucket reads
    // Bytes allocated for the selection's reusable scratch (the workers' run arenas, bins, token
    // runs and dense arrays), as the lane's workspace keeps them after this query.
    size_t stage1_scratch_bytes = 0;
};
}  // namespace mars::search
