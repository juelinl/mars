// Routing (route.hpp): the centroid router's batched route.
#include "search/stages/routing/route.hpp"
#include <stdexcept>
#include "exec/team.hpp"
#include "search/stages/routing/centroid_router.hpp"

namespace mars::search {
leaf_routes route(const exec::team& team,
                  const centroid_router& router,
                  query_object* queries,
                  size_t num_query_tokens,
                  size_t nprobe) {
    leaf_routes routes(num_query_tokens);
    router.route(team, queries, num_query_tokens, nprobe, routes);
    return routes;
}
}  // namespace mars::search
