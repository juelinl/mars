#pragma once
// Document-to-document Chamfer kernels for the placement kNN graph (construction/knn_graph.cpp,
// construction/knn_kernels.cpp): one-bit SymRaBitQ codes with AVX-512 popcount or AMX-INT8, and
// float tokens with AMX-BF16. Header only: include it only from files compiled with
// -mamx-tile -mamx-int8 -mamx-bf16 -mavx512bf16 -mavx512vpopcntdq.
//
// Chamfer of documents X and Y is 1/2 (mean over x of max over y + mean over y of max over x) of
// the token similarity. One-bit similarity: s = (D - 2 hamming(x, y)) * ginv_x * ginv_y / D.
// A corpus pads every document to a multiple of 16 tokens with zero codes, since the kernels
// read whole 16-token tiles.
//
// Kernels, each scoring one document pair; the anchor x is prepared once per group of candidates:
//   chamfer_one_bit_avx512  one-bit, AVX-512 popcount (any CPU with AVX512-VPOPCNTDQ)
//   chamfer_one_bit_amx     one-bit, AMX-INT8 on 0/1 bytes (anchor: build_one_bit_amx_anchor);
//                           the same scores bit for bit
//   chamfer_bf16_amx        float tokens in bf16, AMX-BF16 (anchor: build_bf16_amx_anchor),
//                           fp32 accumulation
//   chamfer_one_bit_avx512_nofactor, chamfer_one_bit_amx_nofactor
//                           one-bit with a constant factor: s = (D - 2 hamming) / D. The token
//                           maxima are taken on the integers and converted once. The factors of
//                           normalized tokens are nearly constant; an all-zero token then scores
//                           as a token with no bits set, not 0.
#include <immintrin.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#include "kernels/chamfer/corpus.hpp"

namespace mars::kernels::chamfer {
constexpr float NEG = -std::numeric_limits<float>::infinity();

// The popcount of padded token t's code.
inline int32_t code_pop(const corpus& c, size_t t) {
    return int32_t(__builtin_popcountll(c.lo[t]) + __builtin_popcountll(c.hi[t]));
}

// float -> bf16, rounded to nearest even: add 0x7fff plus the lowest kept bit, keep the high half.
inline uint16_t to_bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return uint16_t((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

// Chamfer from the per-token maxima, summed in token order (all kernels).
inline float finish(const float* xmax, size_t lx, const float* ymax, size_t ly) {
    float a = 0, b = 0;
    for (size_t i = 0; i < lx; ++i)
        a += xmax[i];
    for (size_t j = 0; j < ly; ++j)
        b += ymax[j];
    return 0.5f * (a / float(lx) + b / float(ly));
}

// finish for the nofactor kernels: xmax and ymax hold int32 maxima of D - 2 hamming.
inline float finish_int(const float* xmax, size_t lx, const float* ymax, size_t ly) {
    const auto* xi = reinterpret_cast<const int32_t*>(xmax);
    const auto* yi = reinterpret_cast<const int32_t*>(ymax);
    int64_t a = 0, b = 0;
    for (size_t i = 0; i < lx; ++i)
        a += xi[i];
    for (size_t j = 0; j < ly; ++j)
        b += yi[j];
    return 0.5f * (float(a) / float(lx) + float(b) / float(ly)) / float(D);
}

// ---- AVX-512 popcount (one-bit) ----
// A token's code is two 64-bit words of sign bits (lo: dims 0-63, hi: dims 64-127). x ^ y has a
// 1 where the signs differ, so hamming(x, y) = popcount(x.lo ^ y.lo) + popcount(x.hi ^ y.hi), and
// t = D - 2 hamming counts matching minus differing bits. Anchor tokens x_i in the outer loop,
// candidate tokens 8 at a time inside, one per 64-bit lane:
//   1. broadcast x_i's two words to all 8 lanes, once per anchor token;
//   2. load 8 candidates' lo and hi words (maskz_loadu: lanes at or past ly read 0, m marks the
//      valid lanes), XOR with x_i and count the set bits per lane (popcnt_epi64): h. Then
//      t = D - 2 h, narrowed to 8 int32 lanes (|t| <= D);
//   3. fold the scores into both maxima: best keeps per lane the maximum over the candidates
//      that lane has seen (lanes outside m keep best), ymax[j .. j + 7] the maximum over the
//      anchor tokens so far (masked load, max, masked store);
//   4. after the candidates, the maximum of best's 8 lanes is x_i's maximum, xmax[i].
// Nothing is prepared per anchor document: every pair reads both documents' codes.

// One-bit, constant factor, AVX-512 popcount: integer maxima of t = D - 2 hamming.
inline float chamfer_one_bit_avx512_nofactor(
    const corpus& c, size_t x, size_t y, float* xmax, float* ymax) {
    const size_t lx = c.len[x], ly = c.len[y], sx = c.start[x], sy = c.start[y];
    auto* xi = reinterpret_cast<int32_t*>(xmax);
    auto* yi = reinterpret_cast<int32_t*>(ymax);
    for (size_t j = 0; j < ly; ++j)
        yi[j] = std::numeric_limits<int32_t>::min();
    const __m512i dim = _mm512_set1_epi64(int64_t(D));
    for (size_t i = 0; i < lx; ++i) {
        const size_t a = sx + i;
        // 1. x_i's words in every lane.
        const __m512i alo = _mm512_set1_epi64(int64_t(c.lo[a])),
                      ahi = _mm512_set1_epi64(int64_t(c.hi[a]));
        __m256i best = _mm256_set1_epi32(std::numeric_limits<int32_t>::min());
        for (size_t j = 0; j < ly; j += 8) {
            const __mmask8 m =
                __mmask8(ly - j >= 8 ? 0xff : (1u << (ly - j)) - 1);  // candidates j .. j + 7 < ly
            // 2. h = popcount(lo ^ lo') + popcount(hi ^ hi') per lane, then t = D - 2 h.
            const __m512i h =
                _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(
                                     alo, _mm512_maskz_loadu_epi64(m, c.lo.data() + sy + j))),
                                 _mm512_popcnt_epi64(_mm512_xor_si512(
                                     ahi, _mm512_maskz_loadu_epi64(m, c.hi.data() + sy + j))));
            const __m256i t = _mm512_cvtepi64_epi32(_mm512_sub_epi64(dim, _mm512_add_epi64(h, h)));
            // 3. x_i's running maximum per lane; candidates' maxima over anchor tokens in yi.
            best = _mm256_mask_max_epi32(best, m, best, t);
            _mm256_mask_storeu_epi32(
                yi + j, m, _mm256_max_epi32(_mm256_maskz_loadu_epi32(m, yi + j), t));
        }
        // 4. The maximum across best's 8 lanes.
        alignas(32) int32_t lanes[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), best);
        int32_t mx = lanes[0];
        for (int k = 1; k < 8; ++k)
            mx = std::max(mx, lanes[k]);
        xi[i] = mx;
    }
    return finish_int(xmax, lx, ymax, ly);
}

// One-bit with per-token factors, AVX-512 popcount: steps 1-4 above on the float scores
// s = t * ginv_x * ginv_y / D.
inline float chamfer_one_bit_avx512(const corpus& c, size_t x, size_t y, float* xmax, float* ymax) {
    const size_t lx = c.len[x], ly = c.len[y], sx = c.start[x], sy = c.start[y];
    for (size_t j = 0; j < ly; ++j)
        ymax[j] = NEG;
    const __m512i dim = _mm512_set1_epi64(int64_t(D));
    for (size_t i = 0; i < lx; ++i) {
        const size_t a = sx + i;
        // 1. x_i's words and factor in every lane.
        const __m512i alo = _mm512_set1_epi64(int64_t(c.lo[a])),
                      ahi = _mm512_set1_epi64(int64_t(c.hi[a]));
        const __m256 ga = _mm256_set1_ps(c.ginv[a]);
        __m256 best = _mm256_set1_ps(NEG);
        for (size_t j = 0; j < ly; j += 8) {
            const __mmask8 m = __mmask8(ly - j >= 8 ? 0xff : (1u << (ly - j)) - 1);
            // 2. h per lane as above.
            const __m512i h =
                _mm512_add_epi64(_mm512_popcnt_epi64(_mm512_xor_si512(
                                     alo, _mm512_maskz_loadu_epi64(m, c.lo.data() + sy + j))),
                                 _mm512_popcnt_epi64(_mm512_xor_si512(
                                     ahi, _mm512_maskz_loadu_epi64(m, c.hi.data() + sy + j))));
            // D - 2h, exact in int then float.
            const __m256 t = _mm256_cvtepi32_ps(
                _mm512_cvtepi64_epi32(_mm512_sub_epi64(dim, _mm512_add_epi64(h, h))));
            // s = t * (ginv_x * (ginv_y * 1 / D)), the 8 candidates' ginv loaded masked.
            const __m256 s = _mm256_mul_ps(
                t,
                _mm256_mul_ps(ga,
                              _mm256_mul_ps(_mm256_maskz_loadu_ps(m, c.ginv.data() + sy + j),
                                            _mm256_set1_ps(1.0f / float(D)))));
            // 3. The two maxima, as above.
            best = _mm256_mask_max_ps(best, m, best, s);
            _mm256_mask_storeu_ps(
                ymax + j, m, _mm256_max_ps(_mm256_maskz_loadu_ps(m, ymax + j), s));
        }
        // 4. The maximum across best's 8 lanes.
        alignas(32) float lanes[8];
        _mm256_store_ps(lanes, best);
        float mx = lanes[0];
        for (int k = 1; k < 8; ++k)
            mx = std::max(mx, lanes[k]);
        xmax[i] = mx;
    }
    return finish(xmax, lx, ymax, ly);
}

// ---- AMX common ----
// AMX has 8 tile registers (tiles 0-7) of up to 16 rows x 64 bytes, moved row by row between a
// tile and memory at a given byte stride (_tile_loadd, _tile_stored), and multiplies that add
// one tile pair's product into a third:
//   _tile_dpbuud(C, A, B)    C: 16 x 16 int32; A: 16 rows x 64 uint8; B: 16 rows x (16 x 4) uint8;
//                            C[m][n] += sum over k < 16, i < 4 of A[m][4 k + i] * B[k][4 n + i]
//   _tile_dpbf16ps(C, A, B)  C: 16 x 16 fp32; A: 16 rows x 32 bf16; B: 16 rows x (16 x 2) bf16;
//                            C[m][n] += sum over k < 16, i < 2 of A[m][2 k + i] * B[k][2 n + i]
// That is C += A B^T over 64 (int8) or 32 (bf16) dimensions, with A row-major (one vector per
// row) and B in the VNNI pair layout: B row k holds, for each of the 16 vectors n side by side,
// the 4 (or 2) consecutive dimensions that A's dimension group k multiplies. Here A rows are 16
// tokens of the candidate y and B columns 16 tokens of the anchor x: a C row holds one candidate
// token's scores against 16 anchor tokens, a C column one anchor token's against 16 candidate
// tokens. The anchor's B tiles are built once per anchor (build_*_anchor), the candidate's A
// tiles once per 16-token tile of each candidate.

// The tile configuration (_tile_loadconfig): palette 1, and per tile its rows and bytes per row.
struct alignas(64) tile_config {
    uint8_t palette = 1, start_row = 0, reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};

// Configures tiles 0-7 as 16 rows x 64 bytes, the full shapes above. The configuration is
// per-thread state, so each thread loads it once. The OS must have granted the tile state first
// (the availability checks in construction/knn_kernels.cpp).
inline void configure() {
    thread_local bool done = false;
    if (done)
        return;
    tile_config cfg;
    for (int i = 0; i < 8; ++i) {
        cfg.rows[i] = 16;
        cfg.colsb[i] = 64;
    }
    _tile_loadconfig(&cfg);
    done = true;
}

// Folds a 16 x 16 score tile in memory (rows: candidate tokens, columns: anchor tokens) into
// rowmax per row and xmax per column, as fold_rows below does.
inline void fold(const float (*s)[16], size_t rows, size_t cols, __m512* rowmax, float* xmax_tile) {
    const __mmask16 m = __mmask16((1u << cols) - 1);
    __m512 col = _mm512_set1_ps(NEG);
    for (size_t r = 0; r < rows; ++r) {
        const __m512 v = _mm512_mask_blend_ps(m, _mm512_set1_ps(NEG), _mm512_load_ps(s[r]));
        rowmax[r] = _mm512_max_ps(rowmax[r], v);
        col = _mm512_max_ps(col, v);
    }
    _mm512_mask_storeu_ps(xmax_tile, m, _mm512_max_ps(_mm512_maskz_loadu_ps(m, xmax_tile), col));
}

// ---- AMX-INT8 (one-bit) ----
// The anchor as B tiles: [tile][chunk][16 rows][16 tokens x 4 bytes]. Row r of chunk k holds
// dimensions 64 k + 4 r .. + 3 of each token as 0/1 bytes; chunk 0 is the lo word (dims 0-63),
// chunk 1 the hi word, each one 1 KiB B tile. With bits as 0/1 bytes, dpbuud's byte products
// are bit ANDs, so its sums count the dimensions where both tokens' bits are 1.
// px: each token's code popcount, padded.
struct int8_anchor {
    std::vector<uint8_t, std::allocator<uint8_t>> b;
    std::vector<float> gx;  // ginv per token, padded
    std::vector<int32_t> px;
};

// Each B row spreads every token's nibble over 4 bytes by a 16-entry table lookup in 32-bit
// lanes.
inline void build_int8_anchor(const corpus& c, size_t x, int8_anchor& a) {
    const size_t tiles = (c.len[x] + 15) / 16;
    a.b.assign(tiles * 2 * 1024 + 64, 0);
    // The first 64-byte aligned byte of a.b, for the aligned 512-bit stores (64 bytes of slack).
    uint8_t* base =
        reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(a.b.data()) + 63) & ~uintptr_t(63));
    // table[v]: nibble v spread over 4 bytes, byte i = bit i of v (0 or 1).
    alignas(64) uint32_t table[16];
    for (uint32_t v = 0; v < 16; ++v)
        table[v] = (v & 1) | ((v >> 1 & 1) << 8) | ((v >> 2 & 1) << 16) | ((v >> 3 & 1) << 24);
    const __m512i tab = _mm512_load_si512(table), fifteen = _mm512_set1_epi64(15);
    for (size_t tile = 0; tile < tiles; ++tile)
        for (size_t k = 0; k < 2; ++k) {
            // Word k of the tile's 16 tokens: tokens 0-7 in w0, 8-15 in w1, one per 64-bit lane.
            const uint64_t* words =
                (k ? c.hi.data() : c.lo.data()) + c.start[x] + tile * 16;  // padding words are 0
            const __m512i w0 = _mm512_loadu_si512(words), w1 = _mm512_loadu_si512(words + 8);
            for (size_t r = 0; r < 16; ++r) {
                // Nibble r (bits 4 r .. 4 r + 3) of every word, narrowed to 32-bit lanes and
                // joined: lane n of nib is token n's nibble.
                const __m512i s = _mm512_set1_epi64(int64_t(4 * r));
                const __m256i n0 =
                    _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(w0, s), fifteen));
                const __m256i n1 =
                    _mm512_cvtepi64_epi32(_mm512_and_si512(_mm512_srlv_epi64(w1, s), fifteen));
                const __m512i nib = _mm512_inserti64x4(_mm512_castsi256_si512(n0), n1, 1);
                // permutexvar: lane n = table[nib[n]], so bytes 4 n .. 4 n + 3 of row r hold
                // token n's bits 4 r .. 4 r + 3, the VNNI layout.
                _mm512_store_si512(base + (tile * 2 + k) * 1024 + 64 * r,
                                   _mm512_permutexvar_epi32(nib, tab));
            }
        }
    a.gx.assign(tiles * 16, 0.f);
    a.px.assign(tiles * 16, 0);
    for (size_t n = 0; n < c.len[x]; ++n) {
        a.gx[n] = c.ginv[c.start[x] + n];
        a.px[n] = code_pop(c, c.start[x] + n);
    }
}

// ---- AMX-BF16 (float) ----
// The anchor as B tiles: [tile][chunk of 32 dims][16 rows][16 tokens x 2 bf16]. Row r of chunk
// k holds dimensions 32 k + 2 r and 32 k + 2 r + 1 of each token. Four chunks, one 1 KiB B tile
// each, cover the D = 128 dimensions.
struct bf16_amx_anchor {
    std::vector<uint8_t> b;
};

// Each row is a gather: the same 4-byte pair from each of the tile's 16 token rows.
inline void build_bf16_amx_anchor(const corpus& c, size_t x, bf16_amx_anchor& a) {
    const size_t tiles = (c.len[x] + 15) / 16;
    a.b.assign(tiles * 4 * 1024 + 64, 0);
    uint8_t* base =
        reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(a.b.data()) + 63) & ~uintptr_t(63));
    // Lane n: the byte offset of token n's row (n * D bf16 values of 2 bytes).
    const __m512i stride =
        _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
                           _mm512_set1_epi32(int(D * 2)));
    for (size_t tile = 0; tile < tiles; ++tile) {
        const uint8_t* rows =
            reinterpret_cast<const uint8_t*>(c.bf16.data() + (c.start[x] + tile * 16) * D);
        for (size_t k = 0; k < 4; ++k)
            for (size_t r = 0; r < 16; ++r)  // dword (32 k + 2 r) / 2 of each of 16 tokens
                _mm512_store_si512(base + (tile * 4 + k) * 1024 + 64 * r,
                                   _mm512_i32gather_epi32(stride, rows + 4 * (16 * k + r), 1));
    }
}

// ---- AMX kernels with two accumulators, stored alternately into two buffers: the next
// anchor-tile pair's multiplies are issued before this pair's epilogue, which folds the scores
// from memory. ----
struct one_bit_amx_anchor {
    int8_anchor base;
    std::vector<int32_t> ux;  // D - 2 p_x per token, padded
};

inline void build_one_bit_amx_anchor(const corpus& c, size_t x, one_bit_amx_anchor& a) {
    build_int8_anchor(c, x, a.base);
    a.ux.assign(a.base.px.size(), 0);
    for (size_t n = 0; n < a.ux.size(); ++n)
        a.ux[n] = int(D) - 2 * a.base.px[n];
}

// Folds rows of scores from row_score(r) into the maxima. Row r of an accumulator tile holds
// candidate token r's scores against the tile's 16 anchor tokens (lane n: anchor token n).
// Lanes at or past `cols` (anchor padding) become -inf; rows at or past `rows` (candidate
// padding) are not read. rowmax[r] keeps the lane-wise maximum over the anchor tiles so far;
// the caller reduces its 16 lanes to ymax once the candidate tile is done. col, the lane-wise
// maximum over the rows, is each anchor token's maximum over this candidate tile, merged into
// xmax_tile.
template <class RowScore>
inline void fold_rows(
    size_t rows, size_t cols, __m512* rowmax, float* xmax_tile, RowScore&& row_score) {
    const __mmask16 m = __mmask16((1u << cols) - 1);
    __m512 col = _mm512_set1_ps(NEG);
    for (size_t r = 0; r < rows; ++r) {
        const __m512 v = _mm512_mask_blend_ps(m, _mm512_set1_ps(NEG), row_score(r));
        rowmax[r] = _mm512_max_ps(rowmax[r], v);
        col = _mm512_max_ps(col, v);
    }
    _mm512_mask_storeu_ps(xmax_tile, m, _mm512_max_ps(_mm512_maskz_loadu_ps(m, xmax_tile), col));
}

// One-bit with per-token factors, AMX-INT8. The tile multiply on 0/1 bytes gives
// ip = popcount(x & y), and hamming = p_x + p_y - 2 ip (p: a code's popcount), so
// t = D - 2 hamming = (D - 2 p_x) - 2 p_y + 4 ip and s = t * ginv_x * (ginv_y / D).
// Tiles: 0, 1 accumulators (16 candidate x 16 anchor tokens, int32); 2, 3 the candidate tile as
// A (16 tokens x 64 dims as 0/1 bytes: lo, hi word); 4, 5 the B chunks (lo, hi) of anchor tile
// xt; 6, 7 those of anchor tile xt + 1.
// Per anchor document (build_one_bit_amx_anchor): the B tiles, ginv_x and D - 2 p_x. Per
// candidate tile yt (16 tokens of y):
//   1. expand the 16 tokens' words into 0/1 byte rows and load them as A tiles 2 and 3, which
//      stay loaded for all anchor tiles; per row r, -2 p_y and ginv_y / D;
//   2. issue(xt, buffer): for anchor tiles xt and xt + 1, zero an accumulator, add the lo and
//      the hi chunk's product (two dpbuud: ip over dims 0-63, then 64-127) and store it:
//      acc[buffer][h][r][n] = ip of candidate token r and anchor token 16 (xt + h) + n;
//   3. issue the next pair into the other buffer before this pair's fold (fold_rows), which
//      turns accumulator row r into 16 scores s and folds them into rowmax[r] and xmax;
//   4. after the last anchor tile, the maximum of rowmax[r]'s 16 lanes is candidate token r's
//      maximum, ymax.
inline float chamfer_one_bit_amx(
    const corpus& c, size_t x, const one_bit_amx_anchor& a, size_t y, float* xmax, float* ymax) {
    configure();
    const size_t lx = c.len[x], ly = c.len[y], xtiles = (lx + 15) / 16, ytiles = (ly + 15) / 16;
    const uint8_t* bbase = reinterpret_cast<const uint8_t*>(
        (reinterpret_cast<uintptr_t>(a.base.b.data()) + 63) & ~uintptr_t(63));
    for (size_t i = 0; i < lx; ++i)
        xmax[i] = NEG;
    alignas(64) uint8_t arows[2][1024];
    alignas(64) int32_t acc[2][2][16][16];  // [buffer][accumulator]
    const __m512i one = _mm512_set1_epi8(1);
    // 2. B tiles 4, 5 hold anchor tile xt's lo and hi chunks; 6, 7 those of tile xt + 1, if any.
    auto issue = [&](size_t xt, int buffer) {  // xt into accumulator 0, xt + 1 into accumulator 1
        _tile_zero(0);
        _tile_loadd(4, bbase + (xt * 2) * 1024, 64);
        _tile_loadd(5, bbase + (xt * 2 + 1) * 1024, 64);
        _tile_dpbuud(0, 2, 4);
        _tile_dpbuud(0, 3, 5);
        _tile_stored(0, acc[buffer][0], 64);
        if (xt + 1 < xtiles) {
            _tile_zero(1);
            _tile_loadd(6, bbase + (xt * 2 + 2) * 1024, 64);
            _tile_loadd(7, bbase + (xt * 2 + 3) * 1024, 64);
            _tile_dpbuud(1, 2, 6);
            _tile_dpbuud(1, 3, 7);
            _tile_stored(1, acc[buffer][1], 64);
        }
    };
    for (size_t yt = 0; yt < ytiles; ++yt) {
        const size_t rows = std::min<size_t>(16, ly - yt * 16), y0 = c.start[y] + yt * 16;
        // 1. Row r of arows[0] and arows[1]: byte b is bit b of token r's lo and hi word, as 0
        //    or 1. maskz_mov uses the word itself as the 64-lane byte mask.
        for (size_t r = 0; r < 16; ++r) {
            _mm512_store_si512(arows[0] + 64 * r,
                               _mm512_maskz_mov_epi8(__mmask64(c.lo[y0 + r]), one));
            _mm512_store_si512(arows[1] + 64 * r,
                               _mm512_maskz_mov_epi8(__mmask64(c.hi[y0 + r]), one));
        }
        _tile_loadd(2, arows[0], 64);
        _tile_loadd(3, arows[1], 64);
        __m512 rowmax[16];
        for (auto& v : rowmax)
            v = _mm512_set1_ps(NEG);
        alignas(64) int32_t cy[16];
        alignas(64) float gs[16];
        for (size_t r = 0; r < 16; ++r) {
            cy[r] = -2 * code_pop(c, y0 + r);
            gs[r] = c.ginv[y0 + r] / float(D);
        }
        // 3. Anchor tiles in pairs: pair xt's products are in acc[buffer] while pair xt + 2's
        //    go to the other buffer.
        issue(0, 0);
        for (size_t xt = 0, buffer = 0; xt < xtiles; xt += 2, buffer ^= 1) {
            if (xt + 2 < xtiles)
                issue(xt + 2, int(buffer ^ 1));  // issued before the epilogue below
            for (size_t h = 0; h < 2 && xt + h < xtiles; ++h) {
                const size_t tile = xt + h;
                // The anchor tile's 16 tokens in lanes: D - 2 p_x and ginv_x.
                const __m512i ux = _mm512_loadu_si512(a.ux.data() + tile * 16);
                const __m512 gx = _mm512_loadu_ps(a.base.gx.data() + tile * 16);
                const auto& ip = acc[buffer][h];
                // t = D - 2 p_x - 2 p_y + 4 ip = D - 2 hamming (exact), s = t * (g_x * gs_y)
                // (per row r: candidate token r's terms broadcast, 4 ip as ip << 2)
                fold_rows(rows,
                          std::min<size_t>(16, lx - tile * 16),
                          rowmax,
                          xmax + tile * 16,
                          [&](size_t r) {
                              const __m512i t =
                                  _mm512_add_epi32(_mm512_add_epi32(ux, _mm512_set1_epi32(cy[r])),
                                                   _mm512_slli_epi32(_mm512_load_si512(ip[r]), 2));
                              return _mm512_mul_ps(_mm512_cvtepi32_ps(t),
                                                   _mm512_mul_ps(gx, _mm512_set1_ps(gs[r])));
                          });
            }
        }
        // 4. Candidate token r's maximum over all anchor tokens: the maximum of rowmax[r]'s lanes.
        for (size_t r = 0; r < rows; ++r)
            ymax[yt * 16 + r] = _mm512_reduce_max_ps(rowmax[r]);
    }
    return finish(xmax, lx, ymax, ly);
}

// One-bit, constant factor, AMX-INT8: chamfer_one_bit_amx with the maxima taken on the integers
// t = D - 2 hamming and converted once in finish_int, so no per-pair conversion or scaling.
// Steps 1-4 as there; the fold is written out on int32 lanes, with INT32_MIN (`floor`) as -inf.
inline float chamfer_one_bit_amx_nofactor(
    const corpus& c, size_t x, const one_bit_amx_anchor& a, size_t y, float* xmax, float* ymax) {
    configure();
    const size_t lx = c.len[x], ly = c.len[y], xtiles = (lx + 15) / 16, ytiles = (ly + 15) / 16;
    const uint8_t* bbase = reinterpret_cast<const uint8_t*>(
        (reinterpret_cast<uintptr_t>(a.base.b.data()) + 63) & ~uintptr_t(63));
    auto* xi = reinterpret_cast<int32_t*>(xmax);
    auto* yi = reinterpret_cast<int32_t*>(ymax);
    const int32_t low = std::numeric_limits<int32_t>::min();
    for (size_t i = 0; i < lx; ++i)
        xi[i] = low;
    alignas(64) uint8_t arows[2][1024];
    alignas(64) int32_t acc[2][2][16][16];  // [buffer][accumulator]
    const __m512i one = _mm512_set1_epi8(1), floor = _mm512_set1_epi32(low);
    auto issue = [&](size_t xt, int buffer) {
        _tile_zero(0);
        _tile_loadd(4, bbase + (xt * 2) * 1024, 64);
        _tile_loadd(5, bbase + (xt * 2 + 1) * 1024, 64);
        _tile_dpbuud(0, 2, 4);
        _tile_dpbuud(0, 3, 5);
        _tile_stored(0, acc[buffer][0], 64);
        if (xt + 1 < xtiles) {
            _tile_zero(1);
            _tile_loadd(6, bbase + (xt * 2 + 2) * 1024, 64);
            _tile_loadd(7, bbase + (xt * 2 + 3) * 1024, 64);
            _tile_dpbuud(1, 2, 6);
            _tile_dpbuud(1, 3, 7);
            _tile_stored(1, acc[buffer][1], 64);
        }
    };
    for (size_t yt = 0; yt < ytiles; ++yt) {
        const size_t rows = std::min<size_t>(16, ly - yt * 16), y0 = c.start[y] + yt * 16;
        for (size_t r = 0; r < 16; ++r) {
            _mm512_store_si512(arows[0] + 64 * r,
                               _mm512_maskz_mov_epi8(__mmask64(c.lo[y0 + r]), one));
            _mm512_store_si512(arows[1] + 64 * r,
                               _mm512_maskz_mov_epi8(__mmask64(c.hi[y0 + r]), one));
        }
        _tile_loadd(2, arows[0], 64);
        _tile_loadd(3, arows[1], 64);
        __m512i rowmax[16];
        for (auto& v : rowmax)
            v = floor;
        alignas(64) int32_t cy[16];
        for (size_t r = 0; r < 16; ++r)
            cy[r] = -2 * code_pop(c, y0 + r);
        issue(0, 0);
        for (size_t xt = 0, buffer = 0; xt < xtiles; xt += 2, buffer ^= 1) {
            if (xt + 2 < xtiles)
                issue(xt + 2, int(buffer ^ 1));
            for (size_t h = 0; h < 2 && xt + h < xtiles; ++h) {
                const size_t tile = xt + h, cols = std::min<size_t>(16, lx - tile * 16);
                const __mmask16 m = __mmask16((1u << cols) - 1);
                const __m512i ux = _mm512_loadu_si512(a.ux.data() + tile * 16);
                const auto& ip = acc[buffer][h];
                __m512i col = floor;
                // t = D - 2 p_x - 2 p_y + 4 ip = D - 2 hamming (exact).
                for (size_t r = 0; r < rows; ++r) {
                    const __m512i t = _mm512_mask_blend_epi32(
                        m,
                        floor,
                        _mm512_add_epi32(_mm512_add_epi32(ux, _mm512_set1_epi32(cy[r])),
                                         _mm512_slli_epi32(_mm512_load_si512(ip[r]), 2)));
                    rowmax[r] = _mm512_max_epi32(rowmax[r], t);
                    col = _mm512_max_epi32(col, t);
                }
                // Merge this candidate tile's anchor-token maxima into xmax, as in fold_rows.
                int32_t* xt_max = xi + tile * 16;
                _mm512_mask_storeu_epi32(
                    xt_max, m, _mm512_max_epi32(_mm512_maskz_loadu_epi32(m, xt_max), col));
            }
        }
        // 4. Each candidate token's maximum: the maximum across rowmax[r]'s lanes.
        for (size_t r = 0; r < rows; ++r)
            yi[yt * 16 + r] = _mm512_reduce_max_epi32(rowmax[r]);
    }
    return finish_int(xmax, lx, ymax, ly);
}

// Float tokens, AMX-BF16: s = <x, y> on bf16 tokens, products summed in fp32 (dpbf16ps: 32 dims
// per multiply, 4 per accumulator). Tiles: 0, 1 accumulators (16 candidate x 16 anchor tokens,
// fp32); 2-5 the candidate tile as A, its 16 tokens' dims 0-31, 32-63, 64-95, 96-127; 6, 7 one
// anchor B chunk at a time.
// Per anchor document (build_bf16_amx_anchor): the B chunks. Per candidate tile yt: load the
// four A tiles straight from the corpus (row stride D * 2 bytes: row r is token r, its 64 bytes
// are 32 dims), then the issue and fold pipeline of chamfer_one_bit_amx (steps 2-4), where the
// accumulators already hold the scores.
inline float chamfer_bf16_amx(
    const corpus& c, size_t x, const bf16_amx_anchor& a, size_t y, float* xmax, float* ymax) {
    configure();
    const size_t lx = c.len[x], ly = c.len[y], xtiles = (lx + 15) / 16, ytiles = (ly + 15) / 16;
    const uint8_t* bbase = reinterpret_cast<const uint8_t*>(
        (reinterpret_cast<uintptr_t>(a.b.data()) + 63) & ~uintptr_t(63));
    for (size_t i = 0; i < lx; ++i)
        xmax[i] = NEG;
    alignas(64) float acc[2][2][16][16];
    auto issue = [&](size_t xt, int buffer) {
        _tile_zero(0);
        if (xt + 1 < xtiles)
            _tile_zero(1);
        // The candidate's four chunks stay in tiles 2-5. Anchor tile xt's four chunks pass
        // through tile 6 one at a time (accumulator 0), anchor tile xt + 1's through tile 7.
        _tile_loadd(6, bbase + (xt * 4 + 0) * 1024, 64);
        _tile_dpbf16ps(0, 2, 6);
        _tile_loadd(6, bbase + (xt * 4 + 1) * 1024, 64);
        _tile_dpbf16ps(0, 3, 6);
        _tile_loadd(6, bbase + (xt * 4 + 2) * 1024, 64);
        _tile_dpbf16ps(0, 4, 6);
        _tile_loadd(6, bbase + (xt * 4 + 3) * 1024, 64);
        _tile_dpbf16ps(0, 5, 6);
        _tile_stored(0, acc[buffer][0], 64);
        if (xt + 1 < xtiles) {
            _tile_loadd(7, bbase + (xt * 4 + 4) * 1024, 64);
            _tile_dpbf16ps(1, 2, 7);
            _tile_loadd(7, bbase + (xt * 4 + 5) * 1024, 64);
            _tile_dpbf16ps(1, 3, 7);
            _tile_loadd(7, bbase + (xt * 4 + 6) * 1024, 64);
            _tile_dpbf16ps(1, 4, 7);
            _tile_loadd(7, bbase + (xt * 4 + 7) * 1024, 64);
            _tile_dpbf16ps(1, 5, 7);
            _tile_stored(1, acc[buffer][1], 64);
        }
    };
    for (size_t yt = 0; yt < ytiles; ++yt) {
        const size_t rows = std::min<size_t>(16, ly - yt * 16);
        const uint16_t* yr = c.bf16.data() + (c.start[y] + yt * 16) * D;
        // A tiles 2-5: 16 token rows of 64 bytes from yr + 32 j, D * 2 bytes apart.
        _tile_loadd(2, yr, D * 2);
        _tile_loadd(3, yr + 32, D * 2);
        _tile_loadd(4, yr + 64, D * 2);
        _tile_loadd(5, yr + 96, D * 2);
        __m512 rowmax[16];
        for (auto& v : rowmax)
            v = _mm512_set1_ps(NEG);
        issue(0, 0);
        for (size_t xt = 0, buffer = 0; xt < xtiles; xt += 2, buffer ^= 1) {
            if (xt + 2 < xtiles)
                issue(xt + 2, int(buffer ^ 1));
            for (size_t h = 0; h < 2 && xt + h < xtiles; ++h) {
                const auto& s = acc[buffer][h];
                fold_rows(rows,
                          std::min<size_t>(16, lx - (xt + h) * 16),
                          rowmax,
                          xmax + (xt + h) * 16,
                          [&](size_t r) { return _mm512_load_ps(s[r]); });
            }
        }
        for (size_t r = 0; r < rows; ++r)
            ymax[yt * 16 + r] = _mm512_reduce_max_ps(rowmax[r]);
    }
    return finish(xmax, lx, ymax, ly);
}
}  // namespace mars::kernels::chamfer
