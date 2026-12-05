#pragma once
// Writes the int8 IVF router (ivf_router.hpp): bundle tier "router_leaves", layout "sq8", file
// router/leaves.sq8.bin. Each leaf (its centroid x, in the rotated basis) is stored as its
// residual r = x - c from its parent coarse centroid c, in int8 with a symmetric per-leaf scale
// s = max |r_i| / 127 (codes round(r_i / s), clamped to +-127), plus its exact FP32 ||r||^2 and
// <c, r>, so that
//   ||q - x||^2 = ||q - c||^2 + ||r||^2 + 2 <c, r> - 2 <q, r>.
// The file (magic "MRSRLI82"), little endian:
//   magic[8]; uint64 leaves n, dimension d, parents P;
//   float32 coarse centroids [P x d];
//   uint64 sizes [P]                               leaves per parent;
//   uint32 ids [n]                                 leaf ids grouped by parent (parents ascending,
//                                                  ids ascending within);
//   float32 scale [n], norm2 [n], coarse_dot [n]   in that grouped order;
//   int8 codes [n x d]                             in that grouped order.
#include <cstddef>
#include <cstdint>
#include <string>

namespace mars::search {
inline constexpr char kIvfRouterMagic[8] = {'M', 'R', 'S', 'R', 'L', 'I', '8', '2'};
inline constexpr const char* kIvfRouterPath = "router/leaves.sq8.bin";  // in a bundle
inline constexpr const char* kIvfRouterLayout = "sq8";
// Writes the router to `path`. points: n x dim leaves; coarse: clusters x dim parents (row major);
// labels: each leaf's parent.
void build_ivf_router(const std::string& path,
                      const float* points,
                      size_t n,
                      size_t dim,
                      const float* coarse,
                      size_t clusters,
                      const uint32_t* labels);
}  // namespace mars::search
