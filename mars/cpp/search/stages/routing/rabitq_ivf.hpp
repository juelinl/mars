#pragma once
// The RaBitQ IVF router. Loads a router file written by build_rabitq_ivf (the RaBitQ library's IVF
// layout with least-significant-bit-first 1-bit codes: L2 metric, flat coarse initializer,
// identity rotator, 1 + 4 or 1 + 8 bits) and routes query tokens given in the index's basis, which
// for the shared router is the index's rotated space. Its points are the leaves, the IVF buckets'
// centroids. With the 16-bit scan query it gives the library's routes bit for bit, without
// linking the library:
//   1. coarse: squared L2 to every coarse centroid as one GEMM; the nearest `probes` buckets per
//      token, each with its exact centroid distance;
//   2. scan: bucket-grouped high-accuracy FastScan of the 1-bit codes with the query's 16-bit
//      LUTs, giving each candidate a lower bound and the 1-bit inner product;
//   3. select: per token, in bucket rank order, refine with the extra-bit code every candidate
//      whose lower bound beats the current k-th distance, keeping the k nearest (in the library's
//      SearchBuffer order).
// With a 1-bit or 4-bit scan query (set_scan_query(bits, slack)), step 2 scores the leaves' signs
// against a narrowed query q' (byte-table FastScan, up to four query tokens per code load): for 1
// bit, alpha sign(q) with alpha the mean magnitude; for 4 bits, RaBitQ's 4-bit levels. Each lower
// bound is widened by slack x |rescale| x ||q - q'|| / 2, the estimate's error scale. Step 3 then
// recomputes the exact 1-bit inner product of every candidate it refines, so a refined distance
// is exact; only pruning uses the estimate.
//
// The coarse layer (ivf_coarse) has three back ends (set_coarse): fp32 (the GEMM above), or bf16
// GEMMs (amx-bf16, avx512-bf16) that shortlist 2 x probes buckets per token, reranked by exact
// FP32 distance. The default router is the int8 IVF router (ivf_router.hpp); this one serves
// bundles without that tier, and --router-leaves rabitq.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "exec/team.hpp"
#include "kernels/query_luts.hpp"
#include "search/stages/routing/ivf_coarse.hpp"

namespace mars::search {
// Loaded once; search() is const and may run on several teams at once.
class rabitq_ivf {
public:
    using profile = router_profile;
    using coarse_backend = ivf_coarse::backend;
    explicit rabitq_ivf(const std::string& path);  // loads and checks a router file

    size_t points() const { return points_; }

    size_t dimension() const { return dim_; }

    size_t clusters() const { return clusters_; }

    size_t bits() const { return ex_bits_ + 1; }

    // Scan query precision: 16 (the 16-bit FastScan tables: the library's routes), 4 or 1 (see
    // above). The 1- and 4-bit scans widen their lower bounds by `slack` error scales (2 serves;
    // tests vary it).
    void set_scan_query(size_t bits, float slack = 2);

    size_t scan_query_bits() const { return scan_bits_; }

    void set_coarse(coarse_backend backend) { coarse_.set_backend(backend); }

    coarse_backend coarse() const { return coarse_.kind(); }

    // Routes `tokens` (<= 32) rotated query rows (tokens x dimension): the k nearest points of
    // each, farthest first (the HNSW route order). `luts` holds the same tokens' 16-bit FastScan
    // LUTs. Runs on `team`, whose scratch it uses, so queries on different teams may route at once.
    void search(const exec::team& team,
                const float* rotated,
                const kernels::query_lut_context& luts,
                size_t tokens,
                size_t k,
                size_t probes,
                std::vector<std::vector<size_t>>& routes,
                profile* out = nullptr) const;

private:
    size_t points_ = 0, dim_ = 0, clusters_ = 0, ex_bits_ = 0, block_bytes_ = 0, ex_bytes_ = 0;
    std::vector<size_t> sizes_, first_block_, first_point_;
    // Per 32 points: codes, f_add[32], f_rescale[32], f_error[32].
    aligned_vector_64<uint8_t> blocks_;
    aligned_vector_64<uint8_t> ex_;  // per point: extra-bit codes, f_add_ex, f_rescale_ex
    std::vector<uint32_t> ids_;      // point ids in file order
    ivf_coarse coarse_;              // the centroids, GEMM and bf16 packings
    // The extra-bit code inner product.
    float (*ip_ex_)(const float*, const uint8_t*, size_t) = nullptr;
    // 1- and 4-bit scans: every point's code unpacked, for refinement's exact inner product.
    aligned_vector_64<uint8_t> codes_;
    size_t scan_bits_ = 16;
    float slack_ = 2;
};
}  // namespace mars::search
