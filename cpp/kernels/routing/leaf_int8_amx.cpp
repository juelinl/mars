// Router int8 leaf scores, AMX-INT8 (leaf_int8.hpp): C tiles 0 and 1 are tokens 0-15 and 16-31
// x 16 leaves (int32); A tiles hold 16 tokens x 64 dimensions, B tiles one block's 64 dimensions
// (16 rows of 16 leaves x 4 bytes, the VNNI layout). At dim 128 the four A tiles stay loaded
// across blocks. Compiled with -mamx-tile -mamx-int8; call only after residual_amx_available(),
// which requests the tile state. The tile configuration is the serving kernels'
// (rerank/residual_int8_amx_tiles.hpp) and is left loaded.
//
// Tiles (every one 16 rows x 64 bytes; _tile_loadd(t, p, stride) reads row r from
// p + r * stride bytes):
//   A 2, 3:  tokens 0-15, dimensions 0-63 and 64-127 (s8 query rows, stride dim bytes; at other
//            dims tile 2 only, one 64-dimension step at a time);
//   A 4, 5:  tokens 16-31, the same dimensions (likewise tile 4 only);
//   B 6, 7:  one block's dimensions 0-63 and 64-127 (other dims: tile 6, step by step); row r
//            holds dimensions 4r .. 4r + 3 of each of the 16 leaves (64 bytes = 16 leaves x 4),
//            the block layout of leaf_int8.hpp;
//   C 0, 1:  tokens 0-15 and 16-31 x 16 leaves, int32 (64-byte rows).
// _tile_dpbssd(c, a, b) (signed x signed bytes): C[i][l] += sum over r < 16, k < 4 of
// A[i][4r + k] B[r][4l + k], the 64-dimension slice of <q_i, r_l>. A half of the tokens with no
// bit in token_mask (lo: tokens 0-15, hi: 16-31) is skipped; its output rows stay unwritten.
#include <immintrin.h>
#include "kernels/routing/leaf_int8.hpp"

namespace mars::kernels::leaf_int8 {
namespace {
struct alignas(64) tile_config {
    uint8_t palette = 1, start_row = 0, reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};
}  // namespace

void scores_amx(
    const query_rows& q, const int8_t* leaves, size_t blocks, uint32_t token_mask, int32_t* out) {
    const size_t dim = q.dim, steps = dim / 64, bytes = block_bytes(dim);
    const bool lo = token_mask & 0xffffu, hi = token_mask >> 16;
    // ldtilecfg operand: palette 1, tiles 0-7 at 16 rows x 64 bytes (colsb = bytes per row), the
    // others unused.
    tile_config c;
    for (int i = 0; i < 8; ++i) {
        c.rows[i] = 16;
        c.colsb[i] = 64;
    }
    _tile_loadconfig(&c);
    const int8_t* q0 = q.s8.data();
    const int8_t* q1 = q0 + 16 * dim;
    if (steps == 2) {
        // dim 128: the whole query (32 tokens x 128 dimensions) fits in A tiles 2-5, loaded once.
        _tile_loadd(2, q0, int(dim));
        _tile_loadd(3, q0 + 64, int(dim));
        _tile_loadd(4, q1, int(dim));
        _tile_loadd(5, q1 + 64, int(dim));
        for (size_t b = 0; b < blocks; ++b) {
            // Per block: its two B tiles (1 KiB each, contiguous), then each token half's 16 x 16
            // scores in two tdpbssd (dimensions 0-63, 64-127), stored as rows 0-15 or 16-31 of
            // the block's 32 x 16 output.
            const int8_t* block = leaves + b * bytes;
            _tile_loadd(6, block, 64);
            _tile_loadd(7, block + 1024, 64);
            int32_t* o = out + b * kMaxTokens * kBlockLeaves;
            if (lo) {
                _tile_zero(0);
                _tile_dpbssd(0, 2, 6);
                _tile_dpbssd(0, 3, 7);
                _tile_stored(0, o, 64);
            }
            if (hi) {
                _tile_zero(1);
                _tile_dpbssd(1, 4, 6);
                _tile_dpbssd(1, 5, 7);
                _tile_stored(1, o + 16 * kBlockLeaves, 64);
            }
        }
    } else {
        // Other dims: per block, dim / 64 steps; step s loads the block's B tile s and, per token
        // half in the mask, that half's A tile of dimensions 64 s .. 64 s + 63 (tiles 2 and 4
        // reloaded), accumulating into C0 and C1.
        for (size_t b = 0; b < blocks; ++b) {
            const int8_t* block = leaves + b * bytes;
            _tile_zero(0);
            _tile_zero(1);
            for (size_t s = 0; s < steps; ++s) {
                _tile_loadd(6, block + s * 1024, 64);
                if (lo) {
                    _tile_loadd(2, q0 + s * 64, int(dim));
                    _tile_dpbssd(0, 2, 6);
                }
                if (hi) {
                    _tile_loadd(4, q1 + s * 64, int(dim));
                    _tile_dpbssd(1, 4, 6);
                }
            }
            int32_t* o = out + b * kMaxTokens * kBlockLeaves;
            if (lo)
                _tile_stored(0, o, 64);
            if (hi)
                _tile_stored(1, o + 16 * kBlockLeaves, 64);
        }
    }
    // No _tile_release: the serving kernels (rerank, refinement) configure each thread once with
    // this same configuration (all tiles 16 x 64 bytes) and expect it to stay loaded.
}
}  // namespace mars::kernels::leaf_int8
