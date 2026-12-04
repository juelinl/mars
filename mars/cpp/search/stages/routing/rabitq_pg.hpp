#pragma once
// The RaBitQ IVF router as the index's proximity_graph (router_pg): the leaves are RaBitQ codes
// (rabitq_ivf.hpp). The default router is the int8 IVF router (ivf_router.hpp); this one serves
// bundles without that tier, and --router-leaves rabitq.
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/query.hpp"
#include "exec/team.hpp"
#include "kernels/query_luts.hpp"
#include "search/stages/routing/rabitq_ivf.hpp"
#include "search/stages/routing/router_pg.hpp"

namespace mars::search {
struct rabitq_pg : router_pg {
    std::unique_ptr<rabitq_ivf> native;
    size_t probes;  // coarse buckets per token; 0: auto (probes_for)

    // Opens the router file `index` and checks it against the IVF: one point per bucket centroid.
    rabitq_pg(size_t clusters, size_t dim, const char* index, const char* probe_count)
        : router_pg(clusters, dim),
          native(std::make_unique<rabitq_ivf>(index)),
          probes(parse_probes(probe_count)) {
        if (native->dimension() != dim || native->points() != clusters)
            throw std::invalid_argument("RaBitQ router index does not match the IVF partitions");
    }

    // The query tokens as contiguous rows, in the team's shared scratch.
    struct route_input {
        std::vector<float> rows;
    };

    // Routes all query tokens at once on `team` with the query's 16-bit FastScan LUTs.
    void route(const exec::team& team,
               const query_object* queries,
               size_t count,
               size_t k,
               std::vector<std::vector<size_t>>& routes) override {
        auto& input = team.shared<route_input>().rows;
        input.resize(count * d);
        for (size_t q = 0; q < count; ++q)
            std::memcpy(input.data() + q * d, queries[q].rotated_query, d * sizeof(float));
        const kernels::query_lut_context luts(queries, count, d);
        native->search(
            team, input.data(), luts, count, k, probes_for(probes, k), routes, &last_profile());
    }
};
}  // namespace mars::search
