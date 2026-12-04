// Selection entry points: checks the scan choice and hands the query to the bucket-owned scan.
#include "search/stages/ivf_scan/ivf_scan.hpp"
#include <stdexcept>
#include "exec/team.hpp"
#include "search/stages/ivf_scan/bucket_owned_scan.hpp"
#include "search/stages/ivf_scan/direct_cluster_scan.hpp"

namespace mars::search {
route_hook begin_bucket_stream(const exec::team& team,
                               const ivf_tier& tier,
                               const scan_choice& choice) {
    const auto* storage = tier.persisted_storage();
    const bool stream = choice.group_batch &&
                        choice.variant == search::ivf_scan_variant::cluster_compact && storage &&
                        storage->has_partition_reader() && tier.scan_config().stream &&
                        !io::reads_on_team(tier.scan_config().fetch.mode);
    if (!stream)
        return {};
    auto& workspace = team_bucket_workspace(team);
    workspace.stream_begin(tier);
    return [&workspace](const std::vector<size_t>& buckets) {
        workspace.stream_submit(buckets);
    };
}

bool submit_bucket_reads(const exec::team& team,
                         const ivf_tier& tier,
                         const bucket_routes& routes,
                         const scan_choice& choice) {
    const auto* storage = tier.persisted_storage();
    if (!choice.group_batch || choice.variant != search::ivf_scan_variant::cluster_compact ||
        !storage || !storage->has_partition_reader() ||
        !io::reads_on_team(tier.scan_config().fetch.mode))
        return false;
    team_bucket_workspace(team).submit_bucket_reads(team, tier, routes);
    return true;
}

std::vector<size_t> scan_candidates(const exec::team& team,
                                    const mvr_index& index,
                                    const ivf_tier& tier,
                                    query_object* queries,
                                    size_t nq,
                                    const bucket_routes& routes,
                                    size_t count,
                                    const scan_choice& choice,
                                    search_profile& profile) {
    std::vector<size_t> ids;
    if (!choice.group_batch)
        throw std::invalid_argument("the per-token scan was removed: use the bucket-owned scan");
    if (nq != 32)
        throw std::invalid_argument("the bucket-owned scan requires 32 query tokens");
    if (choice.variant != search::ivf_scan_variant::cluster_compact)
        throw std::invalid_argument(
            "the grouped batched scan was removed; use cluster_compact, or a group batch of 0 for the per-token path");
    rank_direct_cluster_routes(
        team,
        tier,
        {routes, queries, index.padded_dim, index.num_docs, count, choice.group_batch},
        choice.variant,
        ids,
        profile);
    return ids;
}
}  // namespace mars::search
