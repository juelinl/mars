#pragma once
// Document-to-document Chamfer kernels for the placement kNN graph (construction/knn_graph.cpp,
// construction/knn_kernels.cpp): one-bit SymRaBitQ codes with AVX-512 popcount or AMX-INT8.
// Header only: include it only from files compiled with -mamx-tile -mamx-int8
// -mavx512vpopcntdq.
//
// Chamfer of documents X and Y is 1/2 (mean over x of max over y + mean over y of max over x) of
// the token similarity. One-bit similarity: s = (D - 2 hamming(x, y)) * ginv_x * ginv_y / D, with
// D = kDim and ginv_x = corpus::inverse_gamma[x]. In the code, X is the anchor document and Y
// the candidate.
// A corpus pads every document to a multiple of 16 tokens with zero codes, since the kernels
// read whole 16-token tiles.
//
// Kernels, each scoring one document pair; the anchor x is prepared once per group of candidates:
//   chamfer_one_bit_avx512  one-bit, AVX-512 popcount (any CPU with AVX512-VPOPCNTDQ)
//   chamfer_one_bit_amx     one-bit, AMX-INT8 on 0/1 bytes (anchor: build_one_bit_amx_anchor);
//                           the same scores bit for bit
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
inline int32_t code_pop(const corpus& input, size_t t) {
    return int32_t(__builtin_popcountll(input.signs_low[t]) +
                   __builtin_popcountll(input.signs_high[t]));
}

// Chamfer from the per-token maxima, summed in token order (all kernels).
inline float finish(const float* xmax,
                    size_t anchor_length,
                    const float* ymax,
                    size_t candidate_length) {
    float a = 0, b = 0;
    for (size_t i = 0; i < anchor_length; ++i)
        a += xmax[i];
    for (size_t j = 0; j < candidate_length; ++j)
        b += ymax[j];
    return 0.5f * (a / float(anchor_length) + b / float(candidate_length));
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

// One-bit with per-token factors, AVX-512 popcount: steps 1-4 above on the float scores
// s = t * ginv_x * ginv_y / D.
inline float chamfer_one_bit_avx512(
    const corpus& input, size_t anchor, size_t candidate, float* xmax, float* ymax) {
    const size_t anchor_length = input.length[anchor], candidate_length = input.length[candidate],
                 anchor_start = input.first_token[anchor],
                 candidate_start = input.first_token[candidate];
    for (size_t j = 0; j < candidate_length; ++j)
        ymax[j] = NEG;
    const __m512i dim = _mm512_set1_epi64(int64_t(input.dim));
    for (size_t i = 0; i < anchor_length; ++i) {
        const size_t a = anchor_start + i;
        // 1. x_i's words and factor in every lane.
        const __m512i alo = _mm512_set1_epi64(int64_t(input.signs_low[a])),
                      ahi = _mm512_set1_epi64(int64_t(input.signs_high[a]));
        const __m256 ga = _mm256_set1_ps(input.inverse_gamma[a]);
        __m256 best = _mm256_set1_ps(NEG);
        for (size_t j = 0; j < candidate_length; j += 8) {
            const __mmask8 m =
                __mmask8(candidate_length - j >= 8 ? 0xff : (1u << (candidate_length - j)) - 1);
            // 2. h per lane as above.
            const __m512i h = _mm512_add_epi64(
                _mm512_popcnt_epi64(_mm512_xor_si512(
                    alo,
                    _mm512_maskz_loadu_epi64(m, input.signs_low.data() + candidate_start + j))),
                _mm512_popcnt_epi64(_mm512_xor_si512(
                    ahi,
                    _mm512_maskz_loadu_epi64(m, input.signs_high.data() + candidate_start + j))));
            // D - 2h, exact in int then float.
            const __m256 t = _mm256_cvtepi32_ps(
                _mm512_cvtepi64_epi32(_mm512_sub_epi64(dim, _mm512_add_epi64(h, h))));
            // s = t * (ginv_x * (ginv_y * 1 / D)), the 8 candidates' ginv loaded masked.
            const __m256 s = _mm256_mul_ps(
                t,
                _mm256_mul_ps(
                    ga,
                    _mm256_mul_ps(
                        _mm256_maskz_loadu_ps(m, input.inverse_gamma.data() + candidate_start + j),
                        _mm256_set1_ps(1.0f / float(input.dim)))));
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
    return finish(xmax, anchor_length, ymax, candidate_length);
}

// ---- AMX common ----
// AMX has 8 tile registers (tiles 0-7) of up to 16 rows x 64 bytes, moved row by row between a
// tile and memory at a given byte stride (_tile_loadd, _tile_stored), and multiplies that add
// one tile pair's product into a third:
//   _tile_dpbuud(C, A, B)    C: 16 x 16 int32; A: 16 rows x 64 uint8; B: 16 rows x (16 x 4) uint8;
//                            C[m][n] += sum over k < 16, i < 4 of A[m][4 k + i] * B[k][4 n + i]
// That is C += A B^T over 64 dimensions, with A row-major (one vector per row) and B in the VNNI
// layout: B row k holds, for each of the 16 vectors n side by side, the 4 consecutive dimensions that A's dimension group k multiplies. Here A rows are 16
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
// popcounts: each token's code popcount (p_x in the formulas), padded.
struct int8_anchor {
    std::vector<uint8_t, std::allocator<uint8_t>> tiles;
    std::vector<float> inverse_gamma;  // per token, padded
    std::vector<int32_t> popcounts;
};

// Each B row spreads every token's nibble over 4 bytes by a 16-entry table lookup in 32-bit
// lanes.
inline void build_int8_anchor(const corpus& input, size_t anchor, int8_anchor& a) {
    const size_t tiles = (input.length[anchor] + 15) / 16;
    a.tiles.assign(tiles * 2 * 1024 + 64, 0);
    // The first 64-byte aligned byte of a.b, for the aligned 512-bit stores (64 bytes of slack).
    uint8_t* base = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(a.tiles.data()) + 63) &
                                               ~uintptr_t(63));
    // table[v]: nibble v spread over 4 bytes, byte i = bit i of v (0 or 1).
    alignas(64) uint32_t table[16];
    for (uint32_t v = 0; v < 16; ++v)
        table[v] = (v & 1) | ((v >> 1 & 1) << 8) | ((v >> 2 & 1) << 16) | ((v >> 3 & 1) << 24);
    const __m512i tab = _mm512_load_si512(table), fifteen = _mm512_set1_epi64(15);
    for (size_t tile = 0; tile < tiles; ++tile)
        for (size_t k = 0; k < 2; ++k) {
            // Word k of the tile's 16 tokens: tokens 0-7 in w0, 8-15 in w1, one per 64-bit lane.
            const uint64_t* words = (k ? input.signs_high.data() : input.signs_low.data()) +
                                    input.first_token[anchor] + tile * 16;  // padding words are 0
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
    a.inverse_gamma.assign(tiles * 16, 0.f);
    a.popcounts.assign(tiles * 16, 0);
    for (size_t n = 0; n < input.length[anchor]; ++n) {
        a.inverse_gamma[n] = input.inverse_gamma[input.first_token[anchor] + n];
        a.popcounts[n] = code_pop(input, input.first_token[anchor] + n);
    }
}

// ---- AMX kernels with two accumulators, stored alternately into two buffers: the next
// anchor-tile pair's multiplies are issued before this pair's epilogue, which folds the scores
// from memory. ----
struct one_bit_amx_anchor {
    int8_anchor base;
    std::vector<int32_t> sign_balance;  // D - 2 x popcount per token, padded
};

inline void build_one_bit_amx_anchor(const corpus& input, size_t anchor, one_bit_amx_anchor& a) {
    build_int8_anchor(input, anchor, a.base);
    a.sign_balance.assign(a.base.popcounts.size(), 0);
    for (size_t n = 0; n < a.sign_balance.size(); ++n)
        a.sign_balance[n] = int(input.dim) - 2 * a.base.popcounts[n];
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
inline float chamfer_one_bit_amx(const corpus& input,
                                 size_t anchor,
                                 const one_bit_amx_anchor& a,
                                 size_t candidate,
                                 float* xmax,
                                 float* ymax) {
    configure();
    const size_t anchor_length = input.length[anchor], candidate_length = input.length[candidate],
                 xtiles = (anchor_length + 15) / 16, ytiles = (candidate_length + 15) / 16;
    const uint8_t* bbase = reinterpret_cast<const uint8_t*>(
        (reinterpret_cast<uintptr_t>(a.base.tiles.data()) + 63) & ~uintptr_t(63));
    for (size_t i = 0; i < anchor_length; ++i)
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
        const size_t rows = std::min<size_t>(16, candidate_length - yt * 16),
                     y0 = input.first_token[candidate] + yt * 16;
        // 1. Row r of arows[0] and arows[1]: byte b is bit b of token r's lo and hi word, as 0
        //    or 1. maskz_mov uses the word itself as the 64-lane byte mask.
        for (size_t r = 0; r < 16; ++r) {
            _mm512_store_si512(arows[0] + 64 * r,
                               _mm512_maskz_mov_epi8(__mmask64(input.signs_low[y0 + r]), one));
            _mm512_store_si512(arows[1] + 64 * r,
                               _mm512_maskz_mov_epi8(__mmask64(input.signs_high[y0 + r]), one));
        }
        _tile_loadd(2, arows[0], 64);
        _tile_loadd(3, arows[1], 64);
        __m512 rowmax[16];
        for (auto& v : rowmax)
            v = _mm512_set1_ps(NEG);
        alignas(64) int32_t cy[16];
        alignas(64) float gs[16];
        for (size_t r = 0; r < 16; ++r) {
            cy[r] = -2 * code_pop(input, y0 + r);
            gs[r] = input.inverse_gamma[y0 + r] / float(input.dim);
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
                const __m512i ux = _mm512_loadu_si512(a.sign_balance.data() + tile * 16);
                const __m512 gx = _mm512_loadu_ps(a.base.inverse_gamma.data() + tile * 16);
                const auto& ip = acc[buffer][h];
                // t = D - 2 p_x - 2 p_y + 4 ip = D - 2 hamming (exact), s = t * (g_x * gs_y)
                // (per row r: candidate token r's terms broadcast, 4 ip as ip << 2)
                fold_rows(rows,
                          std::min<size_t>(16, anchor_length - tile * 16),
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
    return finish(xmax, anchor_length, ymax, candidate_length);
}

}  // namespace mars::kernels::chamfer
