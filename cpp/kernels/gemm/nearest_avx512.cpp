// FP32 nearest-centroid kernel on AVX-512 (kernels/gemm/nearest.hpp): 8
// queries x 32 centroids per step, FMA accumulators in registers, exact scores
// ||c||^2 - 2 <q, c> offered to the running top-m.
//
// Centroids are packed [block of 16][dim][16] (pack() in nearest.cpp): one 64-byte load reads
// dimension k of 16 consecutive centroids, one per lane. A step (8 queries x centroids
// j .. j + 31) keeps 16 accumulators, acc[i][h] lane l = <query i, centroid j + 16 h + l>; per
// dimension k it loads the two centroid vectors once, broadcasts each query's coordinate k to
// all 16 lanes, and multiply-adds (8 x 2 FMAs per two loads).
#include <immintrin.h>
#include <algorithm>
#include <cstring>
#include "kernels/gemm/nearest.hpp"
#include "kernels/gemm/nearest_top_avx512.hpp"

namespace mars::kernels::nearest {
namespace {
constexpr size_t kFp32Rows = 8;  // queries per step
// Centroids per chunk, reused by every query block (512 KiB fp32 at dim 128).
constexpr size_t kFp32Chunk = 1024;
}  // namespace

void top_m_fp32(const packed_centroids& c,
                const float* queries,
                size_t num_queries,
                detail::top_rows& top) {
    const size_t dim = c.dim;
    alignas(64) float tail[kFp32Rows * 512];
    for (size_t chunk = 0; chunk < c.padded; chunk += kFp32Chunk) {
        const size_t chunk_end = std::min(c.padded, chunk + kFp32Chunk);
        for (size_t q0 = 0; q0 < num_queries; q0 += kFp32Rows) {
            const size_t rows = std::min(kFp32Rows, num_queries - q0);
            const float* q = queries + q0 * dim;
            if (rows < kFp32Rows) {
                // The microkernel reads 8 rows: a short last block runs on a zero-padded copy.
                std::memset(tail, 0, sizeof(float) * kFp32Rows * dim);
                std::memcpy(tail, q, sizeof(float) * rows * dim);
                q = tail;
            }
            for (size_t j = chunk; j < chunk_end; j += 32) {
                const float* b0 = c.fp32.data() + j * dim;  // centroids j .. j + 15
                const float* b1 = b0 + 16 * dim;            // centroids j + 16 .. j + 31
                __m512 acc[kFp32Rows][2];
                for (size_t i = 0; i < kFp32Rows; ++i)
                    acc[i][0] = acc[i][1] = _mm512_setzero_ps();
                for (size_t k = 0; k < dim; ++k) {
                    // Dimension k of the 32 centroids (aligned loads: 64-byte packing rows).
                    const __m512 c0 = _mm512_load_ps(b0 + k * 16), c1 = _mm512_load_ps(b1 + k * 16);
                    for (size_t i = 0; i < kFp32Rows; ++i) {
                        // q[i][k] in every lane: lane l of acc[i][h] gains
                        // q[i][k] * c_{j + 16 h + l}[k].
                        const __m512 x = _mm512_set1_ps(q[i * dim + k]);
                        acc[i][0] = _mm512_fmadd_ps(x, c0, acc[i][0]);
                        acc[i][1] = _mm512_fmadd_ps(x, c1, acc[i][1]);
                    }
                }
                const __m512 n0 = _mm512_loadu_ps(c.norms.data() + j),
                             n1 = _mm512_loadu_ps(c.norms.data() + j + 16);
                const __m512 minus2 = _mm512_set1_ps(-2.0f);
                // |c|^2 - 2 <q, c> (fmadd(acc, -2, norm)) of the real rows, to each row's top-m.
                for (size_t i = 0; i < rows; ++i)
                    top.offer32(q0 + i,
                                _mm512_fmadd_ps(acc[i][0], minus2, n0),
                                _mm512_fmadd_ps(acc[i][1], minus2, n1),
                                uint32_t(j));
            }
        }
    }
}
}  // namespace mars::kernels::nearest
