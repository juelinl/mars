// AVX512-BF16 nearest-centroid kernel (kernels/gemm/nearest.hpp), for CPUs with AVX512-BF16 but
// no AMX (Cooper Lake; AMD Zen 4 and 5). It reads the AMX packing: for each block of 16
// centroids, dimension pair p is one 64-byte row (16 centroids x 2 bf16), exactly the vdpbf16ps
// operand. 8 queries x 32 centroids per step: each step broadcasts a query's bf16 pair and
// issues two vdpbf16ps (16 fp32 lanes x 2 products each), so at the same instruction rate it
// does twice the multiply-adds of the FP32 FMA kernel.
//
// _mm512_dpbf16_ps(acc, x, c) treats x and c as 16 pairs of bf16 (one pair per 32-bit lane) and
// adds, in fp32, acc[l] += x[2l] c[2l] + x[2l + 1] c[2l + 1]. With x = query i's dimensions 2p,
// 2p + 1 in every lane and c = packing row p (lane l: the same two dimensions of centroid l),
// lane l of acc[i][h] gains the pair's share of <query i, centroid j + 16 h + l>; dim / 2 pairs
// complete it. Same register blocking as the FP32 kernel.
#include <immintrin.h>
#include <algorithm>
#include <cstring>
#include "kernels/gemm/nearest.hpp"
#include "kernels/gemm/nearest_top_avx512.hpp"

namespace mars::kernels::nearest {
namespace {
// Queries per step; centroids per L2-resident chunk (512 KiB bf16 at dim 128).
constexpr size_t kRows = 8, kChunk = 2048;
}  // namespace

void top_m_avx512_bf16(const packed_centroids& c,
                       const uint16_t* queries,
                       size_t num_queries,
                       detail::top_rows& top) {
    const size_t dim = c.dim, pairs = dim / 2;
    alignas(64) uint16_t tail[kRows * 512];
    const __m512 minus2 = _mm512_set1_ps(-2.0f);
    for (size_t chunk = 0; chunk < c.padded; chunk += kChunk) {
        const size_t chunk_end = std::min(c.padded, chunk + kChunk);
        for (size_t q0 = 0; q0 < num_queries; q0 += kRows) {
            const size_t rows = std::min(kRows, num_queries - q0);
            const uint16_t* q = queries + q0 * dim;
            if (rows < kRows) {
                std::memset(tail, 0, 2 * kRows * dim);
                std::memcpy(tail, q, 2 * rows * dim);
                q = tail;
            }
            // Query pairs as 32-bit words: word p of row i is dims 2p, 2p+1.
            const uint32_t* qw = reinterpret_cast<const uint32_t*>(q);
            for (size_t j = chunk; j < chunk_end; j += 32) {
                const uint16_t* b0 = c.bf16.data() + j * dim;
                const uint16_t* b1 = b0 + 16 * dim;
                __m512 acc[kRows][2];
                for (size_t i = 0; i < kRows; ++i)
                    acc[i][0] = acc[i][1] = _mm512_setzero_ps();
                for (size_t p = 0; p < pairs; ++p) {
                    // Row p of each 16-centroid block (B tile p / 16, row p % 16: 32 bf16 at
                    // p * 32); the casts only retype the 512 bits as 32 bf16.
                    const __m512bh c0 = (__m512bh)_mm512_load_si512(b0 + p * 32);
                    const __m512bh c1 = (__m512bh)_mm512_load_si512(b1 + p * 32);
                    for (size_t i = 0; i < kRows; ++i) {
                        // Query i's pair p (one 32-bit word) copied to all 16 lanes.
                        const __m512bh x = (__m512bh)_mm512_set1_epi32(int(qw[i * pairs + p]));
                        acc[i][0] = _mm512_dpbf16_ps(acc[i][0], x, c0);
                        acc[i][1] = _mm512_dpbf16_ps(acc[i][1], x, c1);
                    }
                }
                // |c|^2 - 2 <q, c> per lane, offered for the block's real rows.
                const __m512 n0 = _mm512_loadu_ps(c.norms.data() + j),
                             n1 = _mm512_loadu_ps(c.norms.data() + j + 16);
                for (size_t i = 0; i < rows; ++i)
                    top.offer32(q0 + i,
                                _mm512_fmadd_ps(acc[i][0], minus2, n0),
                                _mm512_fmadd_ps(acc[i][1], minus2, n1),
                                uint32_t(j));
            }
        }
    }
}

// All scores (nearest.hpp scores), 8 queries x 32 centroids per step: top_m_avx512_bf16's
// microkernel, then masked stores of the scores (lanes of padding centroids, j >= count, are
// left unwritten).
void scores_avx512_bf16(const packed_centroids& c,
                        const uint16_t* queries,
                        size_t num_queries,
                        size_t begin,
                        size_t end,
                        float* out,
                        size_t stride) {
    const size_t dim = c.dim, pairs = dim / 2;
    alignas(64) uint16_t tail[kRows * 512];
    const __m512 minus2 = _mm512_set1_ps(-2.0f);
    for (size_t q0 = 0; q0 < num_queries; q0 += kRows) {
        const size_t rows = std::min(kRows, num_queries - q0);
        const uint16_t* q = queries + q0 * dim;
        if (rows < kRows) {
            std::memset(tail, 0, 2 * kRows * dim);
            std::memcpy(tail, q, 2 * rows * dim);
            q = tail;
        }
        const uint32_t* qw = reinterpret_cast<const uint32_t*>(q);
        for (size_t j = begin; j < end; j += 32) {
            const uint16_t* b0 = c.bf16.data() + j * dim;
            const uint16_t* b1 = b0 + 16 * dim;
            __m512 acc[kRows][2];
            for (size_t i = 0; i < kRows; ++i)
                acc[i][0] = acc[i][1] = _mm512_setzero_ps();
            for (size_t p = 0; p < pairs; ++p) {
                const __m512bh c0 = (__m512bh)_mm512_load_si512(b0 + p * 32);
                const __m512bh c1 = (__m512bh)_mm512_load_si512(b1 + p * 32);
                for (size_t i = 0; i < kRows; ++i) {
                    const __m512bh x = (__m512bh)_mm512_set1_epi32(int(qw[i * pairs + p]));
                    acc[i][0] = _mm512_dpbf16_ps(acc[i][0], x, c0);
                    acc[i][1] = _mm512_dpbf16_ps(acc[i][1], x, c1);
                }
            }
            const __m512 n0 = _mm512_loadu_ps(c.norms.data() + j),
                         n1 = _mm512_loadu_ps(c.norms.data() + j + 16);
            const size_t valid = j < c.count ? std::min<size_t>(32, c.count - j) : 0;
            const __mmask16 m0 = __mmask16((1u << std::min<size_t>(16, valid)) - 1);
            const __mmask16 m1 = __mmask16(valid > 16 ? (1u << (valid - 16)) - 1 : 0);
            for (size_t i = 0; i < rows; ++i) {
                _mm512_mask_storeu_ps(
                    out + (q0 + i) * stride + j, m0, _mm512_fmadd_ps(acc[i][0], minus2, n0));
                _mm512_mask_storeu_ps(
                    out + (q0 + i) * stride + j + 16, m1, _mm512_fmadd_ps(acc[i][1], minus2, n1));
            }
        }
    }
}
}  // namespace mars::kernels::nearest
