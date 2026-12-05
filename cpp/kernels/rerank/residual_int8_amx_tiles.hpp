#pragma once
// AMX-INT8 tile kernels of the integer rerank, shared by the files compiled with AMX flags
// (-mamx-tile -mamx-int8): rerank/residual_int8_amx.cpp and refine/one_bit_amx.cpp, whose
// sign-word refinement runs the 4-bit block kernels on 0/1 bytes. Include only from those
// files. Tiles: 0-3 accumulators (16 x 16 int32), 4-5 code and sign bytes (16 x 64), 6-7 query
// high and low bytes (16 rows of 4 dimensions x 16 queries).
//
// Logical product: for one block b of 16 document tokens t and one group of 16 query tokens q
// (16 lanes of the query layout), the 16 x 16 int32 matrix of sum_d c_td q_dq over the padded
// dimensions d, accumulated one chunk k (64 dimensions) per tile instruction. Physical tiles,
// rows x bytes per row (configure()):
//   A (tile 4, 5): 16 x 64 bytes, unsigned; row r = token 16 b + r, byte j = its dimension
//                  64 k + j.
//   B (tile 6, 7): 16 x 64 bytes, signed, VNNI layout (query_layout::high and low, built once
//                  per query): row i holds dimensions 64 k + 4 i .. 64 k + 4 i + 3, its bytes
//                  4 q .. 4 q + 3 the 4 values of query lane q.
//   C (tile 0-3):  16 x 16 int32; C[r][q] for token row r and query lane q.
// _tile_dpbusd(C, A, B) adds to each C[r][q] the 64 products A[r][4 i + j] * B[i][4 q + j]
// (i < 16, j < 4), unsigned byte times signed byte, summed in int32: one chunk's dot products
// for all 256 (token, query) pairs. The codes are non-negative, so they take the unsigned side as
// they are, with no bias correction. The int16 query does not fit a byte, so it is split
// q16 = 256 high + low (both int8) and each code tile is multiplied by both, into separate
// accumulators that the epilogue recombines. A chunk loop over k = 0 .. dim / 64 - 1 completes
// the dot products.
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include "kernels/rerank/residual_int_avx512.hpp"

namespace mars::kernels::amx_tiles {
using namespace residual_int;

struct alignas(64) tile_config {
    uint8_t palette = 1, start_row = 0, reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};

// Tiles 0-3 accumulators (16 x 16 int32), 4-5 code and sign bytes (16 x 64), 6-7 query high and
// low bytes (16 rows of 4 dimensions x 16 queries): palette 1, all 8 tiles 16 rows x 64 bytes
// (colsb: bytes per row). _tile_loadconfig sets the shapes for the calling thread, which keeps
// them until it loads another configuration.
inline void configure() {
    tile_config c;
    for (int i = 0; i < 8; ++i) {
        c.rows[i] = 16;
        c.colsb[i] = 64;
    }
    _tile_loadconfig(&c);
}

// Per-document scratch: tokens as tile rows [block][chunk][16 rows][64 bytes]
// (4-bit values, or 8-bit sign bytes), plus 8-bit code rows for a partial
// last block. Only padding rows are zeroed.
struct amx_document {
    const residual_document* doc;
    size_t dim, chunks, blocks;
    uint8_t* rows;        // decoded tiles
    const uint8_t* tail;  // 8-bit codes of the last block when partial, else null

    // A tile of token block b, dimensions [64 k, 64 k + 64): pointer and stride (bytes from one
    // row to the next). 4-bit: the decoded rows, 1024 contiguous bytes. 8-bit: the code bytes in
    // the record itself (a token's record is dim bytes, so the stride is dim); a partial last
    // block reads `tail`, whose missing rows are zero, so the 16-row load reads nothing past the
    // document's codes.
    const uint8_t* values(size_t b, size_t k, size_t& stride) const {
        if (doc->bits == 4) {
            stride = 64;
            return rows + (b * chunks + k) * 1024;
        }
        if (tail && b + 1 == blocks) {
            stride = dim;
            return tail + 64 * k;
        }
        stride = dim;  // full blocks load the record directly
        return doc->records + 16 * b * dim + 64 * k;
    }

    // 8-bit: the same tile's sign bytes (0 / 1, decoded into `rows`), stride 64.
    const uint8_t* signs(size_t b, size_t k) const { return rows + (b * chunks + k) * 1024; }
};

// Combines the stored accumulators of `rows` tokens into scores. Q8 (int8 query): acc[0] = C,
// and for 8-bit codes acc[1] = S. `wide`: also the bounds maxima (finish_widened); `token`: also
// the argmax (finish_argmax), the first row being token `first`. acc[i] is accumulator tile i as
// stored by _tile_stored: row r (one __m512i) holds token r's 16 query lanes. Per row, shifts
// (x 256) and adds rebuild the full int32 dot product from the partial accumulators (see the
// file comment of residual_int8_amx.cpp); finish_* turns it into the float score and folds it
// into the per-lane maxima `best`.
template <bool Eight, bool Q8 = false>
inline void epilogue(const int32_t (*acc)[16][16],
                     size_t rows,
                     const float* factors,
                     __m512 s,
                     __m512 cb,
                     __m512& best,
                     widened_lanes* wide = nullptr,
                     __m512i* token = nullptr,
                     int32_t first = 0) {
    // The row's token index, stepped per row (finish_argmax).
    __m512i id = _mm512_set1_epi32(first);
    for (size_t r = 0; r < rows; ++r, id = _mm512_add_epi32(id, _mm512_set1_epi32(1))) {
        if constexpr (Q8) {
            // 4-bit: C; 8-bit: 256 S + C.
            __m512i total = _mm512_load_si512(acc[0][r]);
            if constexpr (Eight)
                total = _mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(acc[1][r]), 8), total);
            if (token)
                finish_argmax(total, s, cb, factors[r], best, *token, id);
            else
                finish_widened(total, s, cb, factors[r], best, wide);
            continue;
        }
        // ch / cl: code x query high / low bytes; sh / sl (8-bit): sign x query high / low bytes.
        // 4-bit: 256 ch + cl; 8-bit: 256 (256 sh + sl + ch) + cl.
        const __m512i ch = _mm512_load_si512(acc[0][r]), cl = _mm512_load_si512(acc[1][r]);
        __m512i total;
        if constexpr (Eight) {
            const __m512i sh = _mm512_load_si512(acc[2][r]), sl = _mm512_load_si512(acc[3][r]);
            const __m512i mid =
                _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(sh, 8), sl), ch);
            total = _mm512_add_epi32(_mm512_slli_epi32(mid, 8), cl);
        } else {
            total = _mm512_add_epi32(_mm512_slli_epi32(ch, 8), cl);
        }
        if (token)
            finish_argmax(total, s, cb, factors[r], best, *token, id);
        else
            finish_widened(total, s, cb, factors[r], best, wide);
    }
}

// The naive schedule's epilogue: each row's 16 query-lane scores, from the same products and
// arithmetic as epilogue's finish(), stored at out + 16 r instead of folded into a running
// maximum (score = (total s - cb) factor_r per lane).
template <bool Eight, bool Q8 = false>
inline void epilogue_store(const int32_t (*acc)[16][16],
                           size_t rows,
                           const float* factors,
                           __m512 s,
                           __m512 cb,
                           float* out) {
    for (size_t r = 0; r < rows; ++r) {
        __m512i total;
        if constexpr (Q8) {
            total = _mm512_load_si512(acc[0][r]);
            if constexpr (Eight)
                total = _mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(acc[1][r]), 8), total);
        } else {
            const __m512i ch = _mm512_load_si512(acc[0][r]), cl = _mm512_load_si512(acc[1][r]);
            if constexpr (Eight) {
                const __m512i sh = _mm512_load_si512(acc[2][r]), sl = _mm512_load_si512(acc[3][r]);
                const __m512i mid =
                    _mm512_add_epi32(_mm512_add_epi32(_mm512_slli_epi32(sh, 8), sl), ch);
                total = _mm512_add_epi32(_mm512_slli_epi32(mid, 8), cl);
            } else {
                total = _mm512_add_epi32(_mm512_slli_epi32(ch, 8), cl);
            }
        }
        _mm512_store_ps(out + 16 * r,
                        _mm512_mul_ps(_mm512_fmsub_ps(_mm512_cvtepi32_ps(total), s, cb),
                                      _mm512_set1_ps(factors[r])));
    }
}

// 4-bit, two token blocks in flight: accumulators 0 and 1 (block b, high and low) and 2 and 3
// (block b + 1), values 4 and 5, query high and low 6 and 7: four independent chains, and each
// query tile load serves both blocks.
// The blocks* kernels share one shape: zero the accumulators, then per chunk k load the A tiles
// (16 tokens x 64 dimensions, stride 64 for decoded rows) and the group's B tiles (high and low
// + 1024 k: chunk k of the query layout), and accumulate each (A, B) product with tdpbusd. The
// caller stores the accumulators and runs the epilogue.
inline void blocks4_pair(const amx_document& d, size_t b, const int8_t* high, const int8_t* low) {
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_zero(3);
    for (size_t k = 0; k < d.chunks; ++k) {
        size_t stride;
        _tile_loadd(4, d.values(b, k, stride), 64);
        _tile_loadd(5, d.values(b + 1, k, stride), 64);
        _tile_loadd(6, high + k * 1024, 64);
        _tile_loadd(7, low + k * 1024, 64);
        // 0 += block b x high, 2 += block b + 1 x high, 1 += block b x low, 3 += block b + 1 x low.
        _tile_dpbusd(0, 4, 6);
        _tile_dpbusd(2, 5, 6);
        _tile_dpbusd(1, 4, 7);
        _tile_dpbusd(3, 5, 7);
    }
}

// 4-bit, one block (an odd last block, or every block under the naive schedule): accumulators
// 0 (high) and 1 (low).
inline void blocks4_single(const amx_document& d, size_t b, const int8_t* high, const int8_t* low) {
    _tile_zero(0);
    _tile_zero(1);
    for (size_t k = 0; k < d.chunks; ++k) {
        size_t stride;
        _tile_loadd(4, d.values(b, k, stride), 64);
        _tile_loadd(6, high + k * 1024, 64);
        _tile_loadd(7, low + k * 1024, 64);
        _tile_dpbusd(0, 4, 6);
        _tile_dpbusd(1, 4, 7);
    }
}

// int8 query, 8-bit codes: accumulators C (codes, 0) and S (signs, 1); query tile 6.
inline void blocks8_q8(const amx_document& d, size_t b, const int8_t* query) {
    _tile_zero(0);
    _tile_zero(1);
    for (size_t k = 0; k < d.chunks; ++k) {
        size_t stride;
        const uint8_t* code = d.values(b, k, stride);
        _tile_loadd(4, code, stride);  // code bytes from the record (stride dim)
        _tile_loadd(5, d.signs(b, k), 64);
        _tile_loadd(6, query + k * 1024, 64);
        _tile_dpbusd(0, 4, 6);  // C += code x q8
        _tile_dpbusd(1, 5, 6);  // S += sign x q8
    }
}

// int8 query, 4-bit pair: accumulators 0 (block b) and 2 (block b + 1).
inline void blocks4_pair_q8(const amx_document& d, size_t b, const int8_t* query) {
    _tile_zero(0);
    _tile_zero(2);
    for (size_t k = 0; k < d.chunks; ++k) {
        size_t stride;
        _tile_loadd(4, d.values(b, k, stride), 64);
        _tile_loadd(5, d.values(b + 1, k, stride), 64);
        _tile_loadd(6, query + k * 1024, 64);
        _tile_dpbusd(0, 4, 6);
        _tile_dpbusd(2, 5, 6);
    }
}

// int8 query, one 4-bit block: accumulator 0.
inline void blocks4_single_q8(const amx_document& d, size_t b, const int8_t* query) {
    _tile_zero(0);
    for (size_t k = 0; k < d.chunks; ++k) {
        size_t stride;
        _tile_loadd(4, d.values(b, k, stride), 64);
        _tile_loadd(6, query + k * 1024, 64);
        _tile_dpbusd(0, 4, 6);
    }
}

// 8-bit: accumulators code high/low (0/1) and sign high/low (2/3), code 4,
// sign 5, query 6/7.
inline void blocks8(const amx_document& d, size_t b, const int8_t* high, const int8_t* low) {
    _tile_zero(0);
    _tile_zero(1);
    _tile_zero(2);
    _tile_zero(3);
    for (size_t k = 0; k < d.chunks; ++k) {
        size_t stride;
        const uint8_t* code = d.values(b, k, stride);
        _tile_loadd(4, code, stride);
        _tile_loadd(5, d.signs(b, k), 64);
        _tile_loadd(6, high + k * 1024, 64);
        _tile_loadd(7, low + k * 1024, 64);
        // 0 += code x high, 2 += sign x high, 1 += code x low, 3 += sign x low.
        _tile_dpbusd(0, 4, 6);
        _tile_dpbusd(2, 5, 6);
        _tile_dpbusd(1, 4, 7);
        _tile_dpbusd(3, 5, 7);
    }
}
}  // namespace mars::kernels::amx_tiles
