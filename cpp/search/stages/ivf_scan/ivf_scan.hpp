#pragma once
// Selection: score the routed leaves' IVF one-bit codes and reduce the per-document maxima to the
// best `count` candidates. The reduce shapes the scan's output, so scan and reduce are one call.
// The scan is the leaf-owned scan (16-, 32- or 64-token queries, a group batch of 1, 2 or 4 query tokens per
// code tile) with the partitioned reduction.
#include "search/ivf_store.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"
#include "search/stages/routing/route.hpp"

namespace mars::search {
// The best `count` documents of the scan and reduce, best first; `profile` gets their timers.
std::vector<size_t> scan_candidates(const exec::team& team,
                                    const corpus_shape& shape,
                                    const ivf_store& store,
                                    query_object* queries,
                                    size_t num_query_tokens,
                                    const leaf_routes& routes,
                                    size_t count,
                                    size_t group_batch,
                                    search_profile& profile);
}  // namespace mars::search
