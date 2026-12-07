#pragma once
// The centroid router: the index's router when serving (the searcher owns it). It routes all of a query's tokens at once on a team: the int8 IVF router (ivf_router)
// probes each token's nearest coarse clusters and scores their leaves' centroids.
#include <algorithm>
#include <cstddef>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>
#include "core/query.hpp"
#include "exec/team.hpp"
#include "search/stages/routing/ivf_coarse.hpp"
#include "search/stages/routing/ivf_router.hpp"

namespace mars::search {
struct centroid_router {
    size_t leaves, d;
    std::unique_ptr<ivf_router> native;
    size_t probes;  // coarse clusters per token; 0: auto (probes_for)

    centroid_router(size_t leaf_count,
                    size_t dim,
                    std::unique_ptr<ivf_router> router,
                    size_t probe_count)
        : leaves(leaf_count), d(dim), native(std::move(router)), probes(probe_count) {
        if (native->dimension() != dim || native->leaves() != leaf_count)
            throw std::invalid_argument("IVF router does not match the IVF leaves");
    }

    // The calling thread's last route (per thread, so concurrent queries do not race).
    static router_profile& last_profile() {
        thread_local router_profile p{};
        return p;
    }

    // Coarse clusters each token probes for k leaves: a fixed count, or 0 = auto, clamp(k, 32, 256).
    // Up to k, more probes add recall at a small routing cost; beyond k they add almost none.
    static size_t probes_for(size_t probes, size_t k) {
        return probes ? probes : std::clamp<size_t>(k, 32, 256);
    }

    // The query tokens as contiguous rows, in the team's shared scratch.
    struct route_input {
        std::vector<float> rows;
    };

    // Each query token's k nearest leaves, farthest first. The int8 router takes at most
    // leaf_int8::kMaxTokens (32) tokens at once, so a 64-token query routes in two halves: a
    // token's leaves depend on that token alone, so the routes are the same. The profile sums the
    // halves (a coarse cluster both halves probe counts twice).
    void route(const exec::team& team,
               const query_object* queries,
               size_t count,
               size_t k,
               std::vector<std::vector<size_t>>& routes) const {
        auto& input = team.shared<route_input>().rows;
        input.resize(count * d);
        for (size_t q = 0; q < count; ++q)
            std::memcpy(input.data() + q * d, queries[q].rotated_query, d * sizeof(float));
        constexpr size_t chunk = kernels::leaf_int8::kMaxTokens;
        if (count <= chunk) {
            native->search(
                team, input.data(), count, k, probes_for(probes, k), routes, &last_profile());
            return;
        }
        routes.assign(count, {});
        router_profile total, part;
        std::vector<std::vector<size_t>> half;
        for (size_t first = 0; first < count; first += chunk) {
            const size_t n = std::min(chunk, count - first);
            native->search(
                team, input.data() + first * d, n, k, probes_for(probes, k), half, &part);
            for (size_t t = 0; t < n; ++t)
                routes[first + t] = std::move(half[t]);
            total += part;
        }
        last_profile() = total;
    }
};
}  // namespace mars::search
