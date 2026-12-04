#pragma once
// The index's IVF: its inverted lists and its router slot (pg_index), where serving installs a
// search::router_pg.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "core/token_types.hpp"

namespace mars {

// A nearest-neighbor index over the IVF centroids, used as the router: search() returns a
// query's k nearest buckets.
struct proximity_graph {
    size_t n;
    size_t d;

    proximity_graph(size_t n, size_t d);

    virtual void search(const float* query, size_t k, std::vector<size_t>& results) = 0;
    virtual ~proximity_graph() = default;
};

// The placeholder router of a loaded index until serving installs a router_pg. Its search()
// throws, so a search without a router fails instead of returning nothing.
struct external_graph : proximity_graph {
    using proximity_graph::proximity_graph;
    void search(const float*, size_t, std::vector<size_t>&) override;
};

// The inverted lists: inv_list holds the token ids of bucket c at [cluster_pos[c],
// cluster_pos[c + 1]). Owns pg_index.
struct ivf_pg {
    size_t n_clusters;
    size_t d;
    proximity_graph* pg_index;

    std::vector<token_id_t> inv_list;
    std::vector<size_t> cluster_pos;

    // The router is external (a search::router_pg replaces pg_index when serving).
    ivf_pg(size_t n_clusters, size_t d);
    ~ivf_pg();
};

}  // namespace mars
