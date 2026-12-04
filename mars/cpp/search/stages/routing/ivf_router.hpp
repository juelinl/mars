#pragma once
// The int8 IVF router, the default router. It routes query tokens (rotated basis) to their nearest
// IVF buckets, the leaves, through a two-level IVF over the leaves' centroids, read from the
// bundle's router_leaves tier (ivf_router_builder.hpp; format 2, layout sq8, is self-contained).
// A leaf is stored as its residual r from its coarse centroid c, in int8 with a scale s_r.
// For a query of up to 32 tokens:
//   1. coarse (ivf_coarse): each token's `probes` nearest coarse buckets and ||q - c||^2, by an
//      FP32 GEMM, or by a bf16 GEMM (AMX-BF16, AVX512-BF16) whose 2 x probes shortlist is reranked
//      by exact FP32 distance;
//   2. buckets: the distinct coarse buckets any token probes, in first-visit order by rank, each
//      with the mask of its probing tokens. Every token's nearest buckets come first, so each
//      token's k-th distance tightens early;
//   3. scores: the query's tokens as int8 (per-token scale s_q = max |q| / 127). For each distinct
//      bucket, <q8_t, r8_l> of all its leaves and all probing tokens at once (kernels::leaf_int8:
//      AMX tiles, VNNI or scalar, which give the same exact int32 scores). Each probing token's
//      distance
//        ||q - c||^2 + ||r||^2 + 2 <c, r> - 2 s_q s_r <q8, r8>
//      enters that token's candidates; a worker keeps those within its running k-th distance;
//   4. pick: per token, the k nearest of all workers' candidates by (distance, leaf id), farthest
//      first.
// There are no bounds and no refinement: routes depend only on the scores, so they are the same
// for any worker count and score kernel.
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "core/query.hpp"
#include "exec/team.hpp"
#include "kernels/routing/leaf_int8.hpp"
#include "search/stages/routing/ivf_coarse.hpp"
#include "search/stages/routing/router_pg.hpp"

namespace mars::search {
// Loaded once; search() is const and may run on several teams at once.
class ivf_router {
public:
    using profile = router_profile;
    // `path`: the router_leaves tier. Format 2 is self-contained. Format 1 (layout int8-residual)
    // takes its coarse centroids and buckets from the RaBitQ router file `rabitq_router` (the
    // bundle's router tier).
    explicit ivf_router(const std::string& path, const std::string& rabitq_router = "");
    // The tier file's format (1 or 2), without loading it. Throws if `path` is not a router_leaves
    // file.
    static int format_of(const std::string& path);

    size_t leaves() const { return leaves_; }

    size_t dimension() const { return dim_; }

    size_t clusters() const { return coarse_.clusters(); }

    int format() const { return format_; }

    const ivf_coarse& coarse_layer() const { return coarse_; }

    void set_coarse(ivf_coarse::backend backend) { coarse_.set_backend(backend); }

    ivf_coarse::backend coarse() const { return coarse_.kind(); }

    void set_leaf_kernel(kernels::leaf_int8::kernel kernel);

    kernels::leaf_int8::kernel leaf_kernel() const { return leaf_kernel_; }

    // Bytes in DRAM: the leaves (codes, sums, factors, ids, bucket offsets) and the coarse
    // centroids.
    size_t bytes() const;
    // Routes `tokens` (<= 32) rotated query rows (tokens x dimension): the k nearest leaves of
    // each, farthest first (the HNSW route order). `distances` (optional): the same entries'
    // distances. Runs on `team`, whose scratch it uses, so queries on different teams may route at
    // once.
    void search(const exec::team& team,
                const float* rotated,
                size_t tokens,
                size_t k,
                size_t probes,
                std::vector<std::vector<size_t>>& routes,
                profile* out = nullptr,
                std::vector<std::vector<float>>* distances = nullptr) const;

private:
    size_t leaves_ = 0, dim_ = 0;
    int format_ = 2;
    ivf_coarse coarse_;
    kernels::leaf_int8::kernel leaf_kernel_ = kernels::leaf_int8::kernel::scalar;
    // Per bucket, 16-leaf blocks (slot = block x 16 + lane; padding lanes are zero codes).
    std::vector<size_t> sizes_, first_slot_;  // per bucket (first_slot_: + total)
    aligned_vector_64<int8_t> leaf_codes_;    // slots x dim (kernels::leaf_int8 block layout)
    std::vector<int32_t> leaf_sums_;          // per slot: code sum (VNNI)
    // Per slot: ||r||^2 + 2 <c, r>, and the residual's scale s_r.
    std::vector<float> leaf_add_, leaf_scale_;
    std::vector<uint32_t> leaf_ids_;  // per slot
};

// The int8 IVF router as the index's proximity_graph.
struct ivf_router_pg : router_pg {
    std::unique_ptr<ivf_router> native;
    size_t probes;  // coarse buckets per token; 0: auto (probes_for)

    ivf_router_pg(size_t clusters,
                  size_t dim,
                  std::unique_ptr<ivf_router> router,
                  size_t probe_count)
        : router_pg(clusters, dim), native(std::move(router)), probes(probe_count) {
        if (native->dimension() != dim || native->leaves() != clusters)
            throw std::invalid_argument("IVF router does not match the IVF partitions");
    }

    // The query tokens as contiguous rows, in the team's shared scratch.
    struct route_input {
        std::vector<float> rows;
    };

    void route(const exec::team& team,
               const query_object* queries,
               size_t count,
               size_t k,
               std::vector<std::vector<size_t>>& routes) override {
        auto& input = team.shared<route_input>().rows;
        input.resize(count * d);
        for (size_t q = 0; q < count; ++q)
            std::memcpy(input.data() + q * d, queries[q].rotated_query, d * sizeof(float));
        native->search(
            team, input.data(), count, k, probes_for(probes, k), routes, &last_profile());
    }
};
}  // namespace mars::search
