// Router int8 leaf scores, AVX-512 VNNI (leaf_int8.hpp): per 16-leaf block, each 64-byte row (16
// leaves x 4 dimensions) is one vpdpbusd operand against a token's 4 query bytes broadcast. The
// query is stored + 128 (unsigned), so <q + 128, r> - 128 sum(r) = <q, r>. Up to four tokens
// share each row load. Compiled with -mavx512vnni -mavx512bw.
//
// _mm512_dpbusd_epi32(acc, a, b): per 32-bit lane l, acc[l] += sum over k < 4 of a.byte[4l + k]
// (unsigned) x b.byte[4l + k] (signed), in int32 without saturation. With b = block row r (lane
// l: dimensions 4r .. 4r + 3 of leaf l) and a = token t's u8 bytes 4r .. 4r + 3 in every lane,
// lane l gains those four dimensions of <q_t + 128, r_l>; dim / 4 rows complete it. Per block:
//   1. correction = 128 x the 16 leaves' code sums (shift left by 7), once for all tokens;
//   2. per group of up to four masked tokens: four accumulators over the block's rows, each row
//      loaded once;
//   3. store acc - correction = <q_t, r_l> as the token's 16 output lanes.
#include <immintrin.h>
#include <cstring>
#include "kernels/routing/leaf_int8.hpp"

namespace mars::kernels::leaf_int8 {
void scores_vnni(const query_rows& q,
                 const int8_t* leaves,
                 const int32_t* sums,
                 size_t blocks,
                 uint32_t token_mask,
                 int32_t* out) {
    const size_t dim = q.dim, rows = dim / 4;
    size_t list[kMaxTokens], n = 0;  // the masked tokens, ascending
    for (size_t t = 0; t < kMaxTokens; ++t)
        if (token_mask >> t & 1)
            list[n++] = t;
    for (size_t b = 0; b < blocks; ++b) {
        const int8_t* block = leaves + b * block_bytes(dim);
        // 1. Lane l: 128 sum(r_l), the +128 offset's share of <q_t + 128, r_l>.
        const __m512i correction =
            _mm512_slli_epi32(_mm512_loadu_si512(sums + b * kBlockLeaves), 7);
        for (size_t i = 0; i < n; i += 4) {
            const size_t m = n - i < 4 ? n - i : 4;
            // 2. Token rows as 32-bit words (word r = dimensions 4r .. 4r + 3); a group of m < 4
            //    repeats its first token in the spare slots, whose results are not stored.
            const uint32_t* w[4];
            for (size_t j = 0; j < 4; ++j)
                w[j] = reinterpret_cast<const uint32_t*>(q.u8.data() +
                                                         list[i + (j < m ? j : 0)] * dim);
            __m512i a0 = _mm512_setzero_si512(), a1 = a0, a2 = a0, a3 = a0;
            for (size_t r = 0; r < rows; ++r) {
                // Row r of the block (16 leaves x 4 bytes) against each token's word r, broadcast.
                const __m512i row = _mm512_loadu_si512(block + r * 64);
                a0 = _mm512_dpbusd_epi32(a0, _mm512_set1_epi32(int(w[0][r])), row);
                a1 = _mm512_dpbusd_epi32(a1, _mm512_set1_epi32(int(w[1][r])), row);
                a2 = _mm512_dpbusd_epi32(a2, _mm512_set1_epi32(int(w[2][r])), row);
                a3 = _mm512_dpbusd_epi32(a3, _mm512_set1_epi32(int(w[3][r])), row);
            }
            // 3. The real tokens' rows of the block's 32 x 16 output.
            const __m512i acc[4] = {a0, a1, a2, a3};
            for (size_t j = 0; j < m; ++j)
                _mm512_storeu_si512(out + (b * kMaxTokens + list[i + j]) * kBlockLeaves,
                                    _mm512_sub_epi32(acc[j], correction));
        }
    }
}
}  // namespace mars::kernels::leaf_int8
