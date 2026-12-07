// AMX-BF16 nearest-centroid kernel (kernels/gemm/nearest.hpp). Per step, 32 queries (two A tiles
// of 16 rows x 32 bf16) times 32 centroids (two B tiles in VNNI pair layout) accumulate into four
// 16 x 16 fp32 C tiles over dim / 32 tdpbf16ps steps; the C tiles go through a 4 KiB buffer to
// the top-m epilogue. Centroids are walked in L2-sized chunks so each chunk is reused by every
// query block.
//
// Notation. An AMX tile is a 2-D register of up to 16 rows x 64 bytes; the tile configuration
// (configure()) sets each tile's rows and bytes per row, and _tile_loadd(t, p, stride) and
// _tile_stored(t, p, stride) copy tile row r from or to p + r * stride bytes. All eight tiles
// here are 16 rows x 64 bytes, read as
//   A (tiles 4, 5):  16 queries x 32 bf16 dimensions, a slice of the row-major query matrix
//                    (stride dim * 2 bytes);
//   B (tiles 6, 7):  16 dimension pairs x 16 centroids x 2 bf16 (pack() in nearest.cpp): row p
//                    holds dimensions 2p and 2p + 1 of each of the 16 centroids side by side
//                    (the VNNI pair layout), 1 KiB contiguous;
//   C (tiles 0-3):   16 queries x 16 centroids, fp32.
// _tile_dpbf16ps(c, a, b): C[i][j] += sum over p < 16 of A[i][2p] B[p][2j] + A[i][2p + 1]
// B[p][2j + 1] (bf16 products accumulated in fp32), the 32-dimension slice of
// <query i, centroid j>; dim / 32 steps complete the inner products.
// A 32 x 32 block (queries q0 + 0..31 x centroids j + 0..31) is four C tiles:
//   C0 = queries 0-15 x centroids 0-15 (A4 B6)    C1 = queries 0-15 x centroids 16-31 (A4 B7)
//   C2 = queries 16-31 x centroids 0-15 (A5 B6)   C3 = queries 16-31 x centroids 16-31 (A5 B7)
#include <immintrin.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include "kernels/gemm/nearest.hpp"
#include "kernels/gemm/nearest_top_avx512.hpp"

namespace mars::kernels::nearest {
namespace {
constexpr size_t kChunk = 2048;  // centroids per chunk (512 KiB bf16 at dim 128)

// The 64-byte operand of _tile_loadconfig (ldtilecfg): palette 1 (16 rows x 64 bytes at most),
// then per tile i its bytes per row colsb[i] and its rows rows[i]; tiles left 0 x 0 are unused.
struct alignas(64) tile_config {
    uint8_t palette = 1, start_row = 0, reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};

// Tiles 0-3 C (query half x centroid half), 4-5 A (queries), 6-7 B (centroids), each 16 rows x
// 64 bytes; the configuration stays loaded on this thread until _tile_release.
void configure() {
    tile_config c;
    for (int i = 0; i < 8; ++i) {
        c.rows[i] = 16;
        c.colsb[i] = 64;
    }
    _tile_loadconfig(&c);
}
}  // namespace

// Linux enables the tile registers per process on request: arch_prctl(ARCH_REQ_XCOMP_PERM,
// XTILEDATA) asks the kernel to save and restore the tile state; without it the first tile
// instruction faults.
bool amx_granted() {
    constexpr long ARCH_REQ_XCOMP_PERM = 0x1023, XFEATURE_XTILEDATA = 18;
    return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
}

// Once per call: the tile configuration and the -2 constant. Per centroid chunk, per block of 32
// queries:
//   1. point A at the block's 32 query rows (q: rows 0-15, q1: rows 16-31); a last block of
//      fewer rows is copied to `tail`, zero padded, since the A tiles always read 16 rows each;
//   2. per block of 32 centroids j: zero C0-C3, then per step s load A4 and A5 (dimensions
//      32 s .. 32 s + 31 of the 32 queries) and B6 and B7 (centroids j .. j + 15 and
//      j + 16 .. j + 31, step s) and issue the four tdpbf16ps;
//   3. store C0-C3 into out[buf] as one 32 x 32 row-major fp32 matrix (row i = query q0 + i,
//      column = centroid);
//   4. epilogue: per query row, scores |c|^2 - 2 <q, c> of the 32 centroids (two 16-lane FMAs),
//      offered to that row's top-m (top_rows::offer32, nearest_top_avx512.hpp).
// Step 4 of a block runs one block late, from the other buffer (the software pipeline below).
void top_m_amx(const packed_centroids& c,
               const uint16_t* queries,
               size_t num_queries,
               detail::top_rows& top) {
    const size_t dim = c.dim, steps = dim / 32, stride = dim * 2;
    alignas(64) uint16_t tail[32 * 512];
    alignas(64) float out[2][32 * 32];  // C tiles of the last two blocks
    configure();
    const __m512 minus2 = _mm512_set1_ps(-2.0f);
    for (size_t chunk = 0; chunk < c.padded; chunk += kChunk) {
        const size_t chunk_end = std::min(c.padded, chunk + kChunk);
        for (size_t q0 = 0; q0 < num_queries; q0 += 32) {
            // 1. The block's queries (bf16, row stride dim).
            const size_t rows = std::min<size_t>(32, num_queries - q0);
            const uint16_t* q = queries + q0 * dim;
            if (rows < 32) {
                std::memset(tail, 0, 2 * 32 * dim);
                std::memcpy(tail, q, 2 * rows * dim);
                q = tail;
            }
            const uint16_t* q1 = q + 16 * dim;
            // 4. Top-m epilogue of the block at centroid j, from out[buf]: row i's 32 inner
            //    products as two 16-lane vectors (centroids j .. j + 15, j + 16 .. j + 31);
            //    fmadd(dot, -2, norm) = |c|^2 - 2 <q, c> per lane. Only the block's real rows are
            //    offered (padded rows of `tail` are skipped).
            auto epilogue = [&](size_t buf, size_t j) {
                const float* o = out[buf];
                const __m512 n0 = _mm512_loadu_ps(c.norms.data() + j),
                             n1 = _mm512_loadu_ps(c.norms.data() + j + 16);
                for (size_t i = 0; i < rows; ++i)
                    top.offer32(q0 + i,
                                _mm512_fmadd_ps(_mm512_load_ps(o + i * 32), minus2, n0),
                                _mm512_fmadd_ps(_mm512_load_ps(o + i * 32 + 16), minus2, n1),
                                uint32_t(j));
            };
            // Software pipeline: block j's tdpbf16ps are issued before block
            // j - 32's epilogue (two score buffers, alternating).
            size_t buf = 0;
            for (size_t j = chunk; j < chunk_end; j += 32) {
                // 2. Two 16-centroid blocks of the packing (dim * 16 bf16 each); step s's B tile
                //    is the 512 bf16 (1 KiB) at s * 512 within a block, its 16 rows contiguous
                //    (stride 64 bytes).
                const uint16_t* b0 = c.bf16.data() + j * dim;
                const uint16_t* b1 = b0 + 16 * dim;
                _tile_zero(0);
                _tile_zero(1);
                _tile_zero(2);
                _tile_zero(3);
                for (size_t s = 0; s < steps; ++s) {
                    // A: 16 query rows from bf16 column 32 s (64 bytes of each row, rows dim * 2
                    // bytes apart).
                    _tile_loadd(4, q + s * 32, stride);
                    _tile_loadd(5, q1 + s * 32, stride);
                    _tile_loadd(6, b0 + s * 512, 64);
                    _tile_loadd(7, b1 + s * 512, 64);
                    // C0 += A4 B6, C1 += A4 B7, C2 += A5 B6, C3 += A5 B7.
                    _tile_dpbf16ps(0, 4, 6);
                    _tile_dpbf16ps(1, 4, 7);
                    _tile_dpbf16ps(2, 5, 6);
                    _tile_dpbf16ps(3, 5, 7);
                }
                if (j > chunk)
                    epilogue(buf ^ 1, j - 32);
                // 3. out[buf]: 32 rows x 32 centroids, 128-byte rows; each C tile fills one
                //    quadrant (rows 0-15 or 16-31 at offset 16 * 32, columns 0-15 or 16-31 at
                //    offset 16).
                _tile_stored(0, out[buf], 128);
                _tile_stored(1, out[buf] + 16, 128);
                _tile_stored(2, out[buf] + 16 * 32, 128);
                _tile_stored(3, out[buf] + 16 * 32 + 16, 128);
                buf ^= 1;
            }
            epilogue(buf ^ 1, chunk_end - 32);  // the chunk's last block, left over by the pipeline
        }
    }
    _tile_release();
}

// All scores (nearest.hpp scores): 32 queries x 32 centroids per step through a 4 KiB buffer.
// The tile steps of top_m_amx (one query block, num_queries <= 32, padded to 32 rows once), then each
// block's |c|^2 - 2 <q, c> written to `out` directly instead of an epilogue; no pipelining.
void scores_amx(const packed_centroids& c,
                const uint16_t* queries,
                size_t num_queries,
                size_t begin,
                size_t end,
                float* out,
                size_t stride) {
    const size_t dim = c.dim, steps = dim / 32, qstride = dim * 2;
    alignas(64) uint16_t tail[32 * 512];
    alignas(64) float block[32 * 32];
    const uint16_t* q = queries;
    if (num_queries < 32) {
        std::memset(tail, 0, 2 * 32 * dim);
        std::memcpy(tail, queries, 2 * num_queries * dim);
        q = tail;
    }
    const uint16_t* q1 = q + 16 * dim;
    configure();
    const __m512 minus2 = _mm512_set1_ps(-2.0f);
    for (size_t j = begin; j < end; j += 32) {
        const uint16_t* b0 = c.bf16.data() + j * dim;
        const uint16_t* b1 = b0 + 16 * dim;
        _tile_zero(0);
        _tile_zero(1);
        _tile_zero(2);
        _tile_zero(3);
        for (size_t s = 0; s < steps; ++s) {
            _tile_loadd(4, q + s * 32, qstride);
            _tile_loadd(5, q1 + s * 32, qstride);
            _tile_loadd(6, b0 + s * 512, 64);
            _tile_loadd(7, b1 + s * 512, 64);
            _tile_dpbf16ps(0, 4, 6);
            _tile_dpbf16ps(1, 4, 7);
            _tile_dpbf16ps(2, 5, 6);
            _tile_dpbf16ps(3, 5, 7);
        }
        _tile_stored(0, block, 128);
        _tile_stored(1, block + 16, 128);
        _tile_stored(2, block + 16 * 32, 128);
        _tile_stored(3, block + 16 * 32 + 16, 128);
        // Lane masks of the real centroids among j .. j + 15 (m0) and j + 16 .. j + 31 (m1): a
        // masked store writes only the lanes whose bit is set, so padding centroids (j >= count)
        // never reach `out`.
        const __m512 n0 = _mm512_loadu_ps(c.norms.data() + j),
                     n1 = _mm512_loadu_ps(c.norms.data() + j + 16);
        const size_t valid = j < c.count ? std::min<size_t>(32, c.count - j) : 0;
        const __mmask16 m0 = __mmask16((1u << std::min<size_t>(16, valid)) - 1);
        const __mmask16 m1 = __mmask16(valid > 16 ? (1u << (valid - 16)) - 1 : 0);
        for (size_t i = 0; i < num_queries; ++i) {
            _mm512_mask_storeu_ps(out + i * stride + j,
                                  m0,
                                  _mm512_fmadd_ps(_mm512_load_ps(block + i * 32), minus2, n0));
            _mm512_mask_storeu_ps(out + i * stride + j + 16,
                                  m1,
                                  _mm512_fmadd_ps(_mm512_load_ps(block + i * 32 + 16), minus2, n1));
        }
    }
    // Left configured: the rerank and refinement kernels load this same configuration once per
    // thread.
}
}  // namespace mars::kernels::nearest
