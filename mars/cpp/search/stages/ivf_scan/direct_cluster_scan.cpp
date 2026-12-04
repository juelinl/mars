// Runs the bucket-owned scan for the search path and copies its timers and I/O counters into the
// search profile. With ivf_settings::stage1_diagnostics it also prints one BUCKET_DIAGNOSTIC JSON
// line per query to stderr.
#include "search/stages/ivf_scan/direct_cluster_scan.hpp"
#include <fmt/format.h>
#include <cstdlib>
#include "core/print.hpp"
#include "search/ivf_tier.hpp"
#include "search/stages/ivf_scan/bucket_owned_scan.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"

using namespace fmt::literals;

namespace mars::search {
void rank_direct_cluster_routes(const exec::team& team,
                                const ivf_tier& cache,
                                const bucket_scan_query& query,
                                search::ivf_scan_variant variant,
                                std::vector<size_t>& ids,
                                search_profile& profile) {
    if (variant != search::ivf_scan_variant::cluster_compact)
        throw std::invalid_argument("the bucket scan requires cluster_compact");
    const auto& config = cache.scan_config().scan;
    bucket_scan_metrics bucket_metrics;
    grouped_scan_timing timing;
    direct_scan_diagnostics diagnostic;
    const bool cost_profile = config.cost_profile;
    diagnostic.cluster_profile = cost_profile;
    last_cluster_cost_trace().clear();
    const bool trace = config.stage1_diagnostics;
    auto& scratch = team_bucket_workspace(team);
    const auto result = bucket_owned_candidates(
        team,
        cache,
        query,
        scratch,
        {timing, (trace || cost_profile) ? &diagnostic : nullptr, &bucket_metrics});
    if (cost_profile)
        last_cluster_cost_trace() = std::move(diagnostic.clusters);
    for (const auto& candidate : result)
        ids.push_back(size_t(candidate.doc_id));
    profile.stage1_prepare_ms = timing.prepare_ms;
    profile.stage1_scan_ms = timing.scan_ms;
    profile.stage1_reduce_ms = timing.reduce_ms;
    profile.stage1_lut_work_ms = timing.lut_ms;
    profile.stage1_scan_work_ms = timing.scan_work_ms;
    profile.stage1_score_work_ms = timing.score_work_ms;
    profile.stage1_regroup_work_ms = timing.regroup_work_ms;
    profile.stage1_reduce_partition_accumulate_work_ms = timing.accumulate_work_ms;
    profile.stage1_reduce_partition_sort_work_ms = timing.topk_work_ms;
    profile.stage1_reduce_merge_ms = timing.merge_ms;
    profile.stage1_reads = bucket_metrics.partition_io.reads;
    profile.stage1_read_bytes = bucket_metrics.partition_io.read_bytes;
    profile.stage1_blocked_ms = bucket_metrics.inline_blocked_ms;
    profile.stage1_scratch_bytes = bucket_metrics.partial_bytes;
    if (trace) {
        const auto& part = bucket_metrics.partition_io;
        print_stderr(
            R"(BUCKET_DIAGNOSTIC {{"buckets":{buckets},"partial_capacity_bytes":{partial_bytes},)"
            R"("partition_reads":{reads},"partition_read_bytes":{read_bytes},)"
            R"("partition_wait_work_ms":{wait_work_ms:g},)"
            R"("partition_allocated_bytes":{allocated_bytes},)"
            R"("peak_bucket_bytes":{peak_bucket_bytes},)"
            R"("materialize_work_ms":{materialize_work_ms:g},"score_work_ms":{score_work_ms:g},)"
            R"("local_merge_work_ms":{local_merge_work_ms:g}}})",
            "buckets"_a = bucket_metrics.buckets,
            "partial_bytes"_a = bucket_metrics.partial_bytes,
            "reads"_a = part.reads,
            "read_bytes"_a = part.read_bytes,
            "wait_work_ms"_a = part.wait_work_ms,
            "allocated_bytes"_a = part.pool.allocated_bytes,
            "peak_bucket_bytes"_a = bucket_metrics.peak_bucket_bytes,
            "materialize_work_ms"_a = bucket_metrics.materialize_work_ms,
            "score_work_ms"_a = bucket_metrics.score_work_ms,
            "local_merge_work_ms"_a = bucket_metrics.local_merge_work_ms);
    }
}
}  // namespace mars::search
