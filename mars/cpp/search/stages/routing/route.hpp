#pragma once
// Routing: each query token's IVF buckets from the index's router (router_pg: the int8 IVF router
// or the RaBitQ router).
#include <cstddef>
#include <functional>
#include <vector>
#include "core/query.hpp"
#include "search/index.hpp"

namespace mars::exec {
class team;
}

namespace mars::search {
using bucket_routes = std::vector<std::vector<size_t>>;  // [query token] -> bucket ids
// Called with a token's buckets as soon as the token is routed, possibly from several of the
// team's workers at once. Lets the IVF scan start reading the buckets early.
using route_hook = std::function<void(const std::vector<size_t>&)>;
// The `nprobe` nearest buckets of each of the `nq` query tokens, all tokens at once on `team`: the
// router's coarse GEMM over the tokens, then the leaf scores. An index whose graph is not a
// router_pg routes one token at a time.
bucket_routes route(const exec::team& team,
                    const mvr_index& index,
                    query_object* queries,
                    size_t nq,
                    size_t nprobe,
                    const route_hook& on_route = {});
}  // namespace mars::search
