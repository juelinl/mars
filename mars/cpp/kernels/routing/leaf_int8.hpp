#pragma once
// The router's int8 leaf scores (search/stages/routing/rabitq_ivf.hpp, int8 leaves): inner
// products of a query's int8 tokens (at most 32) with a coarse bucket's int8 leaf residuals, 16
// leaves per block, for all tokens at once.
//   amx:    AMX-INT8 tdpbssd; tokens are the A tiles (16 tokens x 64 dimensions), leaves the B
//           tiles.
//   vnni:   AVX-512 VNNI vpdpbusd (unsigned x signed): the query offset by +128, corrected with
//           the leaves' code sums; only the tokens in the mask are computed.
//   scalar: reference loops.
// All three give identical int32 scores.
#include <cstddef>
#include <cstdint>
#include "core/aligned_allocator.hpp"

namespace mars::kernels::leaf_int8 {
enum class kernel {
    scalar,
    vnni,
    amx
};
const char* name(kernel);  // scalar | vnni | amx
bool available(kernel);
kernel best_available();  // amx > vnni > scalar
// Leaves per block, and the most query tokens one call scores.
constexpr size_t block_leaves = 16, max_tokens = 32;

// One query's tokens: int8 rows (max_tokens x dim, zero rows past `tokens`) and the same values
// + 128 for VNNI.
struct query_rows {
    size_t dim = 0, tokens = 0;
    aligned_vector_64<int8_t> s8;
    aligned_vector_64<uint8_t> u8;

    void resize(size_t d, size_t t) {
        dim = d;
        tokens = t;
        s8.assign(max_tokens * d, 0);
        u8.assign(max_tokens * d, 128);
    }
};

// Block layout (VNNI): per 16-leaf block, dim / 4 rows of 16 leaves x 4 dimensions (dim bytes
// per leaf); the AMX B tile of 64 dimensions is rows [16 s, 16 s + 16), 1 KiB contiguous.
inline size_t block_bytes(size_t dim) {
    return block_leaves * dim;
}

// Scores of `blocks` consecutive blocks at `leaves`: out[(b * 32 + t) * 16 + l] = <q_t, r_l> for
// every token t in `token_mask` (other rows unspecified). `sums` (16 per block) are the leaves'
// code sums (vnni only). Throws unless dim % 64 == 0 and tokens <= 32.
void scores(kernel k,
            const query_rows& q,
            const int8_t* leaves,
            const int32_t* sums,
            size_t blocks,
            uint32_t token_mask,
            int32_t* out);
}  // namespace mars::kernels::leaf_int8
