#pragma once
// A bucket router, installed as the index's proximity_graph when serving: the int8 IVF router
// (ivf_router_pg, the default) or the RaBitQ IVF router (rabitq_pg). route() routes all of a
// query's tokens at once on a team, which is what the search calls. search() routes one token on
// the calling thread (the proximity_graph interface).
#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>
#include "core/query.hpp"
#include "exec/team.hpp"
#include "search/stages/routing/ivf_coarse.hpp"
#include "search/stages/routing/ivf_pg.hpp"

namespace mars::search {
// The router: a coarse k-means layer over the leaves, the IVF buckets' centroids. Each query token
// probes its nearest coarse buckets and scores their leaves.
struct router_pg : proximity_graph {
    using proximity_graph::proximity_graph;

    // The calling thread's last route (per thread, so concurrent queries do not race).
    static router_profile& last_profile() {
        thread_local router_profile p{};
        return p;
    }

    // Coarse buckets each token probes for k leaves: a fixed count, or 0 = auto, clamp(k, 32, 256).
    // Up to k, more probes add recall at a small routing cost; beyond k they add almost none.
    static size_t probes_for(size_t probes, size_t k) {
        return probes ? probes : std::clamp<size_t>(k, 32, 256);
    }

    // "auto" -> 0, otherwise the count.
    static size_t parse_probes(const std::string& value) {
        return value == "auto" ? 0 : std::stoull(value);
    }

    // Each query token's k nearest buckets, farthest first (the HNSW route order).
    virtual void route(const exec::team& team,
                       const query_object* queries,
                       size_t count,
                       size_t k,
                       std::vector<std::vector<size_t>>& routes) = 0;

    // proximity_graph interface (one token, serial).
    void search(const float* query, size_t k, std::vector<size_t>& results) override {
        query_object single(const_cast<float*>(query), d, 1);
        std::vector<std::vector<size_t>> routes;
        const exec::team serial(1);
        route(serial, &single, 1, k, routes);
        results = std::move(routes[0]);
    }
};
}  // namespace mars::search
