#pragma once
// The coarse layer of the IVF router (ivf_router): the coarse k-means centroids (FP32,
// in the rotated basis) and each query token's nearest `probes` coarse clusters. Back ends
// (set_backend):
//   fp32         squared-L2 scores of all tokens against every centroid as one GEMM
//                (coarse_gemm.hpp); the nearest `probes` by (score, id) (coarse_select.hpp);
//   avx512-bf16, amx-bf16
//                bf16 GEMMs (kernels::nearest::scores) that shortlist 2 x probes coarse clusters per
//                token, reranked by exact FP32 squared L2 (ties by id).
// Each pick carries its centroid distance (select's `distance`):
//   l2       the exact FP32 L2 distance, for every back end: the RaBitQ estimator's input;
//   squared  the squared distance. fp32 takes it from the GEMM score (||q||^2 + ||c||^2 -
//            2 <q, c>, at least 0), the bf16 back ends from their rerank. The int8 router uses it.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "exec/team.hpp"
#include "kernels/gemm/nearest.hpp"
#include "search/stages/routing/coarse_gemm.hpp"

namespace mars::search {
// Per-query router phase times and counters (mars_search's router_* fields), for both routers.
struct router_profile {
    double prepare_ms = 0, coarse_ms = 0, scan_ms = 0, select_ms = 0;
    double coarse_gemm_ms = 0;  // part of coarse_ms
    // int8 router: leaf scores and per-token candidates (its scan_ms is 0; select_ms is the pick).
    double leaf_ms = 0;
    size_t candidates = 0, refinements = 0;
    size_t distinct_coarse_clusters = 0, distinct_leaves = 0;  // over all the query's tokens

    router_profile& operator+=(const router_profile& o) {
        prepare_ms += o.prepare_ms, coarse_ms += o.coarse_ms, scan_ms += o.scan_ms;
        select_ms += o.select_ms, coarse_gemm_ms += o.coarse_gemm_ms, leaf_ms += o.leaf_ms;
        candidates += o.candidates, refinements += o.refinements;
        distinct_coarse_clusters += o.distinct_coarse_clusters;
        distinct_leaves += o.distinct_leaves;
        return *this;
    }
};

// The coarse centroids and their selection kernels. Configured before queries; select() is const
// and runs on any team.
class ivf_coarse {
public:
    enum class backend {
        kFp32,
        kAvx512Bf16,
        kAmxBf16
    };
    // auto (the first of amx-bf16, avx512-bf16, fp32 that this CPU supports) | amx-bf16 |
    // avx512-bf16 | fp32. Throws for a back end the CPU lacks.
    static backend named(const std::string& name);
    static const char* name(backend);
    enum class distance {
        kL2,
        kSquared
    };

    // A selected coarse cluster and its distance (select's `kind`).
    struct pick {
        uint32_t id;
        float distance;
    };

    ivf_coarse() = default;
    // clusters x dim centroids, row major (dim % 16 == 0 for the AVX-512 distance kernel).
    ivf_coarse(std::vector<float> centroids, size_t clusters, size_t dim);

    size_t clusters() const { return clusters_; }

    size_t dimension() const { return dim_; }

    const float* centroid(size_t c) const { return centroids_.data() + c * dim_; }

    const std::vector<float>& centroids() const { return centroids_; }

    void set_backend(backend kind);

    backend kind() const { return kind_; }

    // out[q * probes + r]: token q's r-th nearest coarse cluster (probes <= clusters). Runs on
    // `team`, using its scratch.
    void select(const exec::team& team,
                const float* rotated,
                size_t num_queries,
                size_t probes,
                distance kind,
                std::vector<pick>& out,
                router_profile& p) const;

private:
    size_t clusters_ = 0, dim_ = 0;
    std::vector<float> centroids_;
    coarse_gemm gemm_;
    backend kind_ = backend::kFp32;
    kernels::nearest::packed_centroids bf16_;
};

// Squared L2 of n floats, accumulated in the AVX-512 layout of the RaBitQ library's kernel (n % 16
// may be nonzero).
float squared_l2(const float* a, const float* b, size_t n);
}  // namespace mars::search
