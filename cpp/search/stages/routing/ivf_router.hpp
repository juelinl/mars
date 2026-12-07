#pragma once
// The int8 IVF router. It routes query tokens (rotated basis) to their nearest
// IVF leaves through a two-level IVF over the leaves' centroids, read from the
// bundle's router_leaves tier (ivf_router_builder.hpp; layout sq8, self-contained).
// A leaf is stored as its residual r from its coarse centroid c, in int8 with a scale s_r.
// For a query of up to 32 tokens:
//   1. coarse (ivf_coarse): each token's `probes` nearest coarse clusters and ||q - c||^2, by an
//      FP32 GEMM, or by a bf16 GEMM (AMX-BF16, AVX512-BF16) whose 2 x probes shortlist is reranked
//      by exact FP32 distance;
//   2. coarse clusters: the distinct coarse clusters any token probes, in first-visit order by rank, each
//      with the mask of its probing tokens. Every token's nearest coarse clusters come first, so each
//      token's k-th distance tightens early;
//   3. scores: the query's tokens as int8 (per-token scale s_q = max |q| / 127). For each distinct
//      coarse cluster, <q8_t, r8_l> of all its leaves and all probing tokens at once (kernels::leaf_int8:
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

namespace mars::search {
// Loaded once; search() is const and may run on several teams at once.
class ivf_router {
public:
    using profile = router_profile;
    // `path`: the router_leaves tier (self-contained: coarse centroids, coarse clusters and leaves),
    // laid out for the kernels on `team`.
    ivf_router(const std::string& path, const exec::team& team);

    size_t leaves() const { return leaves_; }

    size_t dimension() const { return dim_; }

    size_t clusters() const { return coarse_.clusters(); }

    const ivf_coarse& coarse_layer() const { return coarse_; }

    void set_coarse(ivf_coarse::backend backend) { coarse_.set_backend(backend); }

    ivf_coarse::backend coarse() const { return coarse_.kind(); }

    void set_leaf_kernel(kernels::leaf_int8::kernel kernel);

    kernels::leaf_int8::kernel leaf_kernel() const { return leaf_kernel_; }

    // Bytes in DRAM: the leaves (codes, sums, factors, ids, coarse cluster offsets) and the coarse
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
    ivf_coarse coarse_;
    kernels::leaf_int8::kernel leaf_kernel_ = kernels::leaf_int8::kernel::kScalar;
    // Per coarse cluster, 16-leaf blocks (slot = block x 16 + lane; padding lanes are zero codes).
    std::vector<size_t> sizes_, first_slot_;  // per coarse cluster (first_slot_: + total)
    aligned_vector_64<int8_t> leaf_codes_;    // slots x dim (kernels::leaf_int8 block layout)
    std::vector<int32_t> leaf_sums_;          // per slot: code sum (VNNI)
    // Per slot: ||r||^2 + 2 <c, r>, and the residual's scale s_r.
    std::vector<float> leaf_add_, leaf_scale_;
    std::vector<uint32_t> leaf_ids_;  // per slot
};

}  // namespace mars::search
