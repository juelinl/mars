#pragma once
// Builds the RaBitQ IVF router file that rabitq_ivf serves: the equivalent of the RaBitQ library's
// ivf::IVF::construct and save as the shared router uses them (L2 metric, identity rotator, flat
// coarse initializer, exact extra-bit scaling), in this project's code layout.
//
// Points are grouped by coarse label in ascending point id. Each group is quantized against its
// coarse centroid in 32-point FastScan batches (1-bit codes with add, rescale and error factors),
// plus per-point extra-bit codes with their add and rescale factors. The file: the "CHRTR001"
// magic, then the library's layout: point, dim, cluster and extra-bit counts; rotator and metric
// types; cluster sizes; the identity rotation; the coarse centroids; batch data; extra-bit data;
// point ids. Batches hold 1-bit codes packed least-significant bit first, as the document tiers
// do. The library packs them most-significant bit first, so its files differ only by a bit
// reversal within each 4-bit code, and in factors by float rounding (the library picks SIMD
// reductions per CPU).
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mars::search {
// The router file's magic.
inline constexpr char kRouterMagic[8] = {'C', 'H', 'R', 'T', 'R', '0', '0', '1'};
// Writes the router file. points: n x dim; coarse: clusters x dim (row major); labels: n coarse
// ids. dim must be a multiple of 64; ex_bits 1..8 (the router serves 4 and 8).
void build_rabitq_ivf(const std::string& path,
                      const float* points,
                      size_t n,
                      size_t dim,
                      const float* coarse,
                      size_t clusters,
                      const uint32_t* labels,
                      size_t ex_bits);

// The coarse layer of a router file, for int8 router tiers of format 1, which keep their buckets
// there: clusters x dim centroids, the cluster sizes and the point ids grouped by cluster
// (ascending within each).
struct rabitq_router_buckets {
    size_t points = 0, dim = 0, clusters = 0;
    std::vector<float> centroids;
    std::vector<uint64_t> sizes;
    std::vector<uint32_t> ids;
};

// Reads only the coarse layer of a router file.
rabitq_router_buckets read_rabitq_router_buckets(const std::string& path);
}  // namespace mars::search
