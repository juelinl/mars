#pragma once
// Nearest-centroid search for index construction (k-means assignment): for each query row, the m
// centroids with the smallest squared L2 distance, as one GEMM with a fused top-m epilogue.
// Scores are |c|^2 - 2 q.c; the query norm is constant per row and left out.
//
// Three back ends (best_available() picks amx, else fp32):
//   fp32:        AVX-512 FMA microkernel (8 queries x 32 centroids), exact; any AVX-512 CPU;
//                close to the FP32 FMA peak.
//   avx512_bf16: vdpbf16ps microkernel (8 x 32) on the bf16 packing. Twice the multiply-adds per
//                instruction, but some CPUs issue it every other cycle on one port, where it
//                runs at half the fp32 kernel's rate; opt-in.
//   amx:         AMX-BF16 tdpbf16ps (32 queries x 32 centroids per step).
// The bf16 back ends round queries and centroids to bf16 and accumulate in fp32; near-ties may
// order differently from fp32.
// Every back end requires AVX-512 (the shared top-m epilogue, nearest_top_avx512.hpp, is AVX-512
// too); there is no scalar path (tests/nearest_test.cpp checks against a double-precision brute
// force). Kernels are single threaded; callers split queries across threads.
#include <cstddef>
#include <cstdint>
#include <vector>
#include "core/aligned_allocator.hpp"

namespace mars::kernels::nearest {
enum class backend {
    kFp32,
    kAvx512Bf16,
    kAmx
};

inline bool uses_bf16(backend b) {
    return b != backend::kFp32;
}

const char* name(backend);  // "fp32", "avx512-bf16", "amx-bf16"

// Centroids packed for one back end. `count` is padded to a multiple of 32
// with +inf norms, which never enter a top-m list.
struct packed_centroids {
    backend kind = backend::kFp32;
    size_t count = 0, padded = 0, dim = 0;
    std::vector<float> norms;          // padded
    aligned_vector_64<float> fp32;     // [block of 16][dim][16]
    aligned_vector_64<uint16_t> bf16;  // [block of 16][dim / 32][16 pairs][16][2]
    // Top-1: 1 forces lane-wise minima, 0 the threshold path; -1 chooses by
    // centroid count (see top_m).
    int lane_top1 = -1;

    size_t bytes() const { return fp32.size() * 4 + bf16.size() * 2 + norms.size() * 4; }
};

// Packs `count` centroids of `dim` dimensions (a multiple of 32, at most 512) for `kind`.
void pack(const float* centroids, size_t count, size_t dim, backend kind, packed_centroids& out);
// AMX-BF16 usable on this CPU and granted by the kernel (checked once).
bool amx_available();
// AVX512-BF16 present on this CPU.
bool avx512_bf16_available();
bool available(backend);
backend best_available();
// Round-to-nearest-even fp32 -> bf16, n values.
void to_bf16(const float* in, uint16_t* out, size_t n);
// Top m (1..256) nearest centroids of each of `num_queries` queries, ascending by
// score; missing entries are +inf / UINT32_MAX. `queries` is fp32 for the
// fp32 back end and bf16 (row stride dim) otherwise. Outputs are num_queries x m.
void top_m(const packed_centroids& c,
           const void* queries,
           size_t num_queries,
           size_t m,
           float* scores,
           uint32_t* ids);
// Every score of `num_queries` (<= 32) bf16 queries (row stride dim) against the centroids [begin, end)
// (multiples of 32, end <= padded): out[q * stride + j] = |c_j|^2 - 2 q.c_j for j < count, for
// the RaBitQ router's bf16 coarse stage. bf16 back ends only (amx: one 32 x 32 tile block per
// step; avx512_bf16: 8 x 32).
void scores(const packed_centroids& c,
            const uint16_t* queries,
            size_t num_queries,
            size_t begin,
            size_t end,
            float* out,
            size_t stride);
}  // namespace mars::kernels::nearest
