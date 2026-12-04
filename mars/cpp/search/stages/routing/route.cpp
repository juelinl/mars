// Routing (route.hpp): the router_pg's batched route, or one token at a time.
#include "search/stages/routing/route.hpp"
#include "exec/team.hpp"
#include "search/stages/routing/router_pg.hpp"

namespace mars::search {
bucket_routes route(const exec::team& team,
                    const mvr_index& index,
                    query_object* queries,
                    size_t nq,
                    size_t nprobe,
                    const route_hook& on_route) {
    bucket_routes routes(nq);
    auto* router = dynamic_cast<search::router_pg*>(index.ivf->pg_index);
    if (router) {
        router->route(team, queries, nq, nprobe, routes);
        if (on_route)
            for (const auto& r : routes)
                on_route(r);
    } else {
        for (size_t j = 0; j < nq; ++j) {
            index.ivf->pg_index->search(queries[j].rotated_query, nprobe, routes[j]);
            if (on_route)
                on_route(routes[j]);
        }
    }
    return routes;
}
}  // namespace mars::search
