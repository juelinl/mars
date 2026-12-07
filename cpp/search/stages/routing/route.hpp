#pragma once
// Routing: each query token's IVF leaves from the index's centroid router (the int8 IVF router).
#include <cstddef>
#include <functional>
#include <vector>
#include "core/query.hpp"

namespace mars::exec {
class team;
}

namespace mars::search {
struct centroid_router;
using leaf_routes = std::vector<std::vector<size_t>>;  // [query token] -> leaf ids
// The `nprobe` nearest leaves of each of the `num_query_tokens` query tokens, all tokens at once on `team`: the
// router's coarse GEMM over the tokens, then the leaf scores.
leaf_routes route(const exec::team& team,
                  const centroid_router& router,
                  query_object* queries,
                  size_t num_query_tokens,
                  size_t nprobe);
}  // namespace mars::search
