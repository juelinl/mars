#pragma once
// Writes the int8 IVF router (ivf_router.hpp): bundle tier "router_leaves", layout "sq8", file
// router/leaves.sq8.bin. Each leaf (a bucket's centroid x, rotated basis) is stored as its
// residual r = x - c from its parent coarse centroid c, in int8 with a symmetric per-leaf scale
// s = max |r_i| / 127 (codes round(r_i / s), clamped to +-127), plus its exact FP32 ||r||^2 and
// <c, r>, so that
//   ||q - x||^2 = ||q - c||^2 + ||r||^2 + 2 <c, r> - 2 <q, r>.
// Format 2 (self-contained; magic "MRSRLI82"), little endian:
//   magic[8]; uint64 leaves n, dimension d, parents P;
//   float32 coarse centroids [P x d];
//   uint64 sizes [P]                               leaves per parent;
//   uint32 ids [n]                                 leaf ids grouped by parent (parents ascending,
//                                                  ids ascending within);
//   float32 scale [n], norm2 [n], coarse_dot [n]   in that grouped order;
//   int8 codes [n x d]                             in that grouped order.
// Format 1 ("MRSRLI81", layout "int8-residual", router/leaves.int8-residual.bin) holds no
// centroids or buckets: magic; uint64 n, d, P; then in leaf id order uint32 parent [n], float32
// scale [n], norm2 [n], coarse_dot [n], int8 codes [n x d]. Its coarse layer comes from the
// bundle's RaBitQ router file; ivf_router reads both. Only format 2 is written.
#include <cstddef>
#include <cstdint>
#include <string>

namespace mars::search {
inline constexpr char kIvfRouterMagic[8] = {'M', 'R', 'S', 'R', 'L', 'I', '8', '2'};
inline constexpr char kIvfRouterMagicV1[8] = {'M', 'R', 'S', 'R', 'L', 'I', '8', '1'};
inline constexpr const char* kIvfRouterPath = "router/leaves.sq8.bin";  // in a bundle
inline constexpr const char* kIvfRouterLayout = "sq8";
// Writes format 2 to `path`. points: n x dim leaves; coarse: clusters x dim parents (row major);
// labels: each leaf's parent.
void build_ivf_router(const std::string& path,
                      const float* points,
                      size_t n,
                      size_t dim,
                      const float* coarse,
                      size_t clusters,
                      const uint32_t* labels);
}  // namespace mars::search
