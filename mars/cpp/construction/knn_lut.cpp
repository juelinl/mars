// The lookup-table Chamfer scorer of the placement kNN graph (knn_kernels.hpp), on AVX-512BW only,
// for CPUs without AVX512-VPOPCNTDQ or AMX such as Skylake and Cascade Lake servers. For each 4-bit
// group g of an anchor token, the table T_g[v] = 4 - popcount(v ^ nibble_g) counts the sign bits
// a candidate nibble v shares with it. Candidate code bytes are transposed (corpus.tb), so one load
// holds byte j of 64 candidate tokens, whose nibbles index T_{2j} and T_{2j+1} with vpshufb. The 32
// lookups summed in bytes give each pair's matches m, and D - 2 hamming = 2 m - D. Scores, maxima
// and sums follow portable_scorer's operations in its order, so the scores equal the other kernels'
// bit for bit.
#include <immintrin.h>
#include <algorithm>
#include <limits>
#include <vector>
#include "construction/knn_kernels.hpp"
#include "kernels/chamfer/chamfer.hpp"

namespace mars::construction::knn_detail {
namespace {
using namespace mars::kernels::chamfer;

class lut_scorer final : public pair_scorer {
public:
    lut_scorer(const corpus& c, bool constant_factor, size_t max_padded)
        : c_(c),
          constant_(constant_factor),
          xbuf_(max_padded),
          ybuf_(max_padded),
          gy_(max_padded + 64),
          tables_(max_padded * 32) {}

    // Builds the anchor's 32 tables per token: tables_[32 i + g] = T_g of token i, from the low
    // 64 code bits for g < 16 and the high 64 bits for the rest.
    void anchor(size_t x) override {
        const size_t lx = c_.len[x], sx = c_.start[x];
        // matches[v] = 4 - popcount(v), v = 0..15
        const __m128i matches = _mm_setr_epi8(4, 3, 3, 2, 3, 2, 2, 1, 3, 2, 2, 1, 2, 1, 1, 0);
        const __m128i v = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        for (size_t i = 0; i < lx; ++i) {
            const uint64_t lo = c_.lo[sx + i], hi = c_.hi[sx + i];
            for (size_t g = 0; g < 32; ++g) {
                const auto nibble = char((g < 16 ? lo >> (4 * g) : hi >> (4 * (g - 16))) & 15);
                // Byte v of shuffle_epi8(matches, v ^ nibble) is 4 - popcount(v ^ nibble).
                tables_[i * 32 + g] =
                    _mm_shuffle_epi8(matches, _mm_xor_si128(v, _mm_set1_epi8(nibble)));
            }
        }
        anchored_ = x;
    }

    float score(size_t x, size_t y) override { return constant_ ? nofactor(x, y) : exact(x, y); }

    float exact(size_t x, size_t y) override {
        if (anchored_ != x)
            anchor(x);
        const size_t lx = c_.len[x], ly = c_.len[y], sx = c_.start[x];
        float* xmax = xbuf_.data();
        float* ymax = ybuf_.data();
        const float neg = -std::numeric_limits<float>::infinity();
        const float* gy = c_.ginv.data() + c_.start[y];
        for (size_t j = 0; j < ly; ++j)
            gy_[j] = gy[j] / float(D);
        // Candidate blocks of 64 tokens in the outer loop, anchor tokens in the inner one, so the
        // block's maxima stay in registers. Masked stores reloaded by the next anchor token would
        // stall, because masked stores do not forward to loads.
        for (size_t t0 = 0; t0 < ly; t0 += 64) {
            const size_t nq = (std::min<size_t>(64, ly - t0) + 15) / 16;
            split(y, t0, ly);
            __mmask16 kq[4];
            __m512 gq[4], ym[4];
            for (size_t q = 0; q < nq; ++q) {
                const size_t left = ly - t0 - 16 * q;
                kq[q] = __mmask16(left >= 16 ? 0xffff : (1u << left) - 1);
                gq[q] = _mm512_maskz_loadu_ps(kq[q], gy_.data() + t0 + 16 * q);
                ym[q] = _mm512_set1_ps(neg);
            }
            for (size_t i = 0; i < lx; ++i) {
                // Byte t of m: the matches of anchor token i and candidate token t0 + t.
                const __m512i m = matches(i);
                const __m512 ga = _mm512_set1_ps(c_.ginv[sx + i]);
                __m512 best = _mm512_set1_ps(neg);
                // Quarter q covers candidates t0 + 16 q onwards. Its 16 match counts are widened to
                // int32, t = 2 m - D and s = t * ginv_x * ginv_y / D. `best` keeps anchor token i's
                // maximum over the valid candidates (mask kq), ym[q] each candidate's maximum over
                // the anchor tokens. Padding lanes of ym are never stored.
                for (size_t q = 0; q < nq; ++q) {
                    const __m512 t = _mm512_cvtepi32_ps(
                        _mm512_sub_epi32(_mm512_slli_epi32(_mm512_cvtepu8_epi32(lane(m, q)), 1),
                                         _mm512_set1_epi32(int(D))));
                    const __m512 s = _mm512_mul_ps(t, _mm512_mul_ps(ga, gq[q]));
                    best = _mm512_mask_max_ps(best, kq[q], best, s);
                    ym[q] = _mm512_max_ps(ym[q], s);
                }
                const float b = _mm512_reduce_max_ps(best);
                xmax[i] = t0 ? (xmax[i] > b ? xmax[i] : b) : b;
            }
            for (size_t q = 0; q < nq; ++q)
                _mm512_mask_storeu_ps(ymax + t0 + 16 * q, kq[q], ym[q]);
        }
        return finish(xmax, lx, ymax, ly);
    }

private:
    // Splits code byte j of candidate tokens t0 .. t0 + 63 of y into its low nibbles (lo_[j]) and
    // high nibbles (hi_[j]). Lanes at or past ly are zero.
    void split(size_t y, size_t t0, size_t ly) {
        const size_t lp = (ly + 15) / 16 * 16, left = ly - t0;
        const uint8_t* b = c_.tb.data() + c_.start[y] * 16 + t0;
        const __mmask64 k = left >= 64 ? ~__mmask64(0) : (__mmask64(1) << left) - 1;
        const __m512i low = _mm512_set1_epi8(15);
        for (size_t j = 0; j < 16; ++j) {
            // Byte j of 64 consecutive tokens. The 16-bit shift moves each byte's high nibble down,
            // and the bits it brings in from the neighbouring byte are masked off.
            const __m512i v = _mm512_maskz_loadu_epi8(k, b + j * lp);
            lo_[j] = _mm512_and_si512(v, low);
            hi_[j] = _mm512_and_si512(_mm512_srli_epi16(v, 4), low);
        }
    }

    // The matches of anchor token i with each token of the split candidate block, one byte each.
    // vpshufb looks up within each 128-bit lane, so each 16-byte table is broadcast to all four,
    // and byte t of a lookup is T[nibble of candidate token t0 + t]. The 32 lookups are summed in
    // bytes, which cannot overflow since the sum is at most 128.
    __m512i matches(size_t i) const {
        const __m128i* T = tables_.data() + i * 32;
        __m512i acc = _mm512_setzero_si512();
        for (size_t j = 0; j < 16; ++j) {
            acc =
                _mm512_add_epi8(acc, _mm512_shuffle_epi8(_mm512_broadcast_i32x4(T[2 * j]), lo_[j]));
            acc = _mm512_add_epi8(
                acc, _mm512_shuffle_epi8(_mm512_broadcast_i32x4(T[2 * j + 1]), hi_[j]));
        }
        return acc;
    }

    // Bytes 16 q .. 16 q + 15 of v. A switch, because the extract's lane index must be a constant.
    static __m128i lane(__m512i v, size_t q) {
        switch (q) {
            case 0:
                return _mm512_extracti32x4_epi32(v, 0);
            case 1:
                return _mm512_extracti32x4_epi32(v, 1);
            case 2:
                return _mm512_extracti32x4_epi32(v, 2);
            default:
                return _mm512_extracti32x4_epi32(v, 3);
        }
    }

    float nofactor(size_t x, size_t y) {
        if (anchored_ != x)
            anchor(x);
        const size_t lx = c_.len[x], ly = c_.len[y];
        auto* xi = reinterpret_cast<int32_t*>(xbuf_.data());
        auto* yi = reinterpret_cast<int32_t*>(ybuf_.data());
        const int32_t low = std::numeric_limits<int32_t>::min();
        for (size_t t0 = 0; t0 < ly; t0 += 64) {
            const size_t nq = (std::min<size_t>(64, ly - t0) + 15) / 16;
            split(y, t0, ly);
            __mmask16 kq[4];
            __m512i ym[4];
            for (size_t q = 0; q < nq; ++q) {
                const size_t left = ly - t0 - 16 * q;
                kq[q] = __mmask16(left >= 16 ? 0xffff : (1u << left) - 1);
                ym[q] = _mm512_set1_epi32(low);
            }
            for (size_t i = 0; i < lx; ++i) {
                const __m512i m = matches(i);  // as in exact(), but maxima of the integer 2 m - D
                __m512i best = _mm512_set1_epi32(low);
                for (size_t q = 0; q < nq; ++q) {
                    const __m512i t =
                        _mm512_sub_epi32(_mm512_slli_epi32(_mm512_cvtepu8_epi32(lane(m, q)), 1),
                                         _mm512_set1_epi32(int(D)));
                    best = _mm512_mask_max_epi32(best, kq[q], best, t);
                    ym[q] = _mm512_max_epi32(ym[q], t);
                }
                const int32_t b = _mm512_reduce_max_epi32(best);
                xi[i] = t0 ? std::max(xi[i], b) : b;
            }
            for (size_t q = 0; q < nq; ++q)
                _mm512_mask_storeu_epi32(yi + t0 + 16 * q, kq[q], ym[q]);
        }
        return finish_int(xbuf_.data(), lx, ybuf_.data(), ly);
    }

    const corpus& c_;
    bool constant_;
    std::vector<float> xbuf_, ybuf_, gy_;
    std::vector<__m128i> tables_;  // anchor tokens x 32 nibble tables
    __m512i lo_[16], hi_[16];      // the split candidate block
    size_t anchored_ = size_t(-1);
};
}  // namespace

bool lut_kernel_available() {
    return __builtin_cpu_supports("avx512bw");
}

std::unique_ptr<pair_scorer> make_lut_scorer(const corpus& c,
                                             bool constant_factor,
                                             size_t max_padded) {
    return std::make_unique<lut_scorer>(c, constant_factor, max_padded);
}
}  // namespace mars::construction::knn_detail
