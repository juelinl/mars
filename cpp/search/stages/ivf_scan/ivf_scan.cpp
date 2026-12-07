// Selection entry point: checks the query and hands it to the leaf-owned scan.
#include "search/stages/ivf_scan/ivf_scan.hpp"
#include <stdexcept>
#include "exec/team.hpp"
#include "search/query_tokens.hpp"
#include "search/stages/ivf_scan/direct_leaf_scan.hpp"
#include "search/stages/ivf_scan/leaf_owned_scan.hpp"

namespace mars::search {
std::vector<size_t> scan_candidates(const exec::team& team,
                                    const corpus_shape& shape,
                                    const ivf_store& store,
                                    query_object* queries,
                                    size_t num_query_tokens,
                                    const leaf_routes& routes,
                                    size_t count,
                                    size_t group_batch,
                                    search_profile& profile) {
    std::vector<size_t> ids;
    if (group_batch != 1 && group_batch != 2 && group_batch != 4)
        throw std::invalid_argument("the leaf-owned scan takes 1, 2 or 4 query tokens per tile");
    if (!supported_query_tokens(num_query_tokens) || routes.size() != num_query_tokens)
        throw std::invalid_argument("the leaf-owned scan requires 16, 32 or 64 query tokens");
    rank_direct_leaf_routes(team,
                            store,
                            {routes, queries, shape.padded_dim, shape.num_docs, count, group_batch},
                            ids,
                            profile);
    return ids;
}
}  // namespace mars::search
