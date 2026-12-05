// Runs the leaf-owned scan for the search path and copies its timers and I/O counters into the
// search profile. With ivf_scan_settings::stage1_diagnostics it also prints one LEAF_DIAGNOSTIC JSON
// line per query to stderr.
#include "search/stages/ivf_scan/direct_leaf_scan.hpp"
#include <fmt/format.h>
#include <cstdlib>
#include "core/print.hpp"
#include "search/ivf_store.hpp"
#include "search/stages/ivf_scan/leaf_owned_scan.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"

using namespace fmt::literals;

namespace mars::search {
void rank_direct_leaf_routes(const exec::team& team,
                             const ivf_store& store,
                             const leaf_scan_query& query,
                             std::vector<size_t>& ids,
                             search_profile& profile) {
    const auto& config = store.scan_config().scan;
    leaf_scan_metrics leaf_metrics;
    grouped_scan_timing timing;
    direct_scan_diagnostics diagnostic;
    const bool cost_profile = config.cost_profile;
    diagnostic.leaf_profile = cost_profile;
    last_leaf_cost_trace().clear();
    const bool trace = config.stage1_diagnostics;
    auto& scratch = team_leaf_workspace(team);
    const auto result = leaf_owned_candidates(
        team,
        store,
        query,
        scratch,
        {timing, (trace || cost_profile) ? &diagnostic : nullptr, &leaf_metrics});
    if (cost_profile)
        last_leaf_cost_trace() = std::move(diagnostic.leaves);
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
    profile.stage1_reads = leaf_metrics.reads;
    profile.stage1_read_bytes = leaf_metrics.read_bytes;
    profile.stage1_blocked_ms = leaf_metrics.inline_blocked_ms;
    profile.stage1_scratch_bytes = leaf_metrics.partial_bytes;
    if (trace) {
        print_stderr(
            R"(LEAF_DIAGNOSTIC {{"leaves":{leaves},"partial_capacity_bytes":{partial_bytes},)"
            R"("partition_reads":{reads},"partition_read_bytes":{read_bytes},)"
            R"("materialize_work_ms":{materialize_work_ms:g},"score_work_ms":{score_work_ms:g},)"
            R"("local_merge_work_ms":{local_merge_work_ms:g}}})",
            "leaves"_a = leaf_metrics.leaves,
            "partial_bytes"_a = leaf_metrics.partial_bytes,
            "reads"_a = leaf_metrics.reads,
            "read_bytes"_a = leaf_metrics.read_bytes,
            "materialize_work_ms"_a = leaf_metrics.materialize_work_ms,
            "score_work_ms"_a = leaf_metrics.score_work_ms,
            "local_merge_work_ms"_a = leaf_metrics.local_merge_work_ms);
    }
}
}  // namespace mars::search
