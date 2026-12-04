#pragma once
// Selection: score the routed buckets' IVF one-bit codes and reduce the per-document maxima to the
// best `count` candidates. The reduce shapes the scan's output, so scan and reduce are one call.
// The scan is the bucket-owned scan (cluster_compact, 32-token queries, a group batch of 1, 2 or
// 4 query tokens per code tile); ivf_settings::reduce picks the reduce.
#include "search/ivf_tier.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
#include "search/stages/routing/route.hpp"

namespace mars::search {
struct scan_choice {
    size_t group_batch = 0;  // query tokens per code tile: 1, 2 or 4 (0 is rejected)
    search::ivf_scan_variant variant = search::ivf_scan_variant::grouped;
};

// When the scan can read its buckets while routing still runs (IVF on SSD read by loader threads,
// MARS_DISK_STREAM on), opens the team's bucket stream and returns the hook through which routing
// feeds it buckets; otherwise returns an empty hook.
route_hook begin_bucket_stream(const exec::team& team,
                               const ivf_tier& tier,
                               const scan_choice& choice);
// Cross-query pipeline: queues the routed buckets' reads now, when the IVF is on SSD and read on
// the team's io_uring rings; the next scan_candidates on the same team consumes them. Returns
// false, with nothing queued, otherwise.
bool submit_bucket_reads(const exec::team& team,
                         const ivf_tier& tier,
                         const bucket_routes& routes,
                         const scan_choice& choice);
// The best `count` documents of the scan and reduce, best first; `profile` gets their timers.
std::vector<size_t> scan_candidates(const exec::team& team,
                                    const mvr_index& index,
                                    const ivf_tier& tier,
                                    query_object* queries,
                                    size_t nq,
                                    const bucket_routes& routes,
                                    size_t count,
                                    const scan_choice& choice,
                                    search_profile& profile);
}  // namespace mars::search
