#pragma once
// Per-row top-m lists shared by the nearest-centroid back ends (AVX-512, as are all of them):
// sorted ascending, with the m-th score as the admission threshold so a 16-lane compare rejects
// most candidates without touching the list.
// A kernel hands each row 32 scores as two 16-lane vectors (offer32); by m, the row's state is
//   m == 1, few centroids (lane mode): 16 running minima, one per lane; compare and blend, no
//           threshold, no list;
//   m <= 8: the sorted list in one 8-lane vector; each admitted score is inserted with a permute
//           (insert);
//   m > 8:  the sorted list in scores and ids; each admitted score is inserted by a scalar shift.
// Outside lane mode a 16-lane compare with the threshold (offer) admits the few lanes worth
// inserting.
#include <immintrin.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

namespace mars::kernels::nearest::detail {
struct top_rows {
    size_t list_length;
    float* scores;  // rows x list_length
    uint32_t* ids;  // rows x list_length
    // Per row, the m-th score: the admission threshold.
    float* threshold;
    // m == 1 lane mode: per-row lane-wise running minimum (rows x 16),
    // reduced in finish(). Small centroid sets improve the best on most
    // offers, so compare + blend beats scalar insertion there.
    float* lane_score = nullptr;
    uint32_t* lane_id = nullptr;
    // m <= 8: each row's sorted list as one 8-wide vector (rows x 8, +inf
    // padded), updated branchlessly; copied to scores / ids in finish().
    float* list_score = nullptr;
    uint32_t* list_id = nullptr;

    void reset(size_t rows) {
        if (list_score)
            for (size_t i = 0; i < rows * 8; ++i) {
                list_score[i] = std::numeric_limits<float>::infinity();
                list_id[i] = UINT32_MAX;
            }
        if (lane_score)
            for (size_t i = 0; i < rows * 16; ++i) {
                lane_score[i] = std::numeric_limits<float>::infinity();
                lane_id[i] = UINT32_MAX;
            }
        for (size_t i = 0; i < rows * list_length; ++i) {
            scores[i] = std::numeric_limits<float>::infinity();
            ids[i] = UINT32_MAX;
        }
        for (size_t r = 0; r < rows; ++r)
            threshold[r] = std::numeric_limits<float>::infinity();
    }

    void insert(size_t row, float v, uint32_t id) {
        if (!(v < threshold[row]))
            return;
        if (list_score) {
            // Position = count of entries <= v (after equals); the entries
            // above it shift up one lane; the 8th falls off.
            float* ls = list_score + row * 8;
            uint32_t* ld = list_id + row * 8;
            const __m256 a = _mm256_load_ps(ls);
            const __m256i ai = _mm256_load_si256(reinterpret_cast<const __m256i*>(ld));
            // One bit per lane, set where the entry is above v: the list is ascending, so the bits
            // are the lanes from the position on (v < threshold = lane m - 1 makes the suffix
            // nonempty).
            // The suffix from the position.
            const __mmask8 gt = _mm256_cmp_ps_mask(a, _mm256_set1_ps(v), _CMP_GT_OQ);
            // `at`: the suffix's first lane (the position); `after`: the lanes past it, which take
            // their left neighbour.
            const __mmask8 after = __mmask8(gt & (gt << 1)), at = __mmask8(gt & ~(gt << 1));
            // permutexvar(index = up): lane i reads lane up[i] = i - 1 (set_epi32 lists lanes
            // 7 .. 0); masked to `after`, the other lanes keep their entries.
            const __m256i up = _mm256_set_epi32(6, 5, 4, 3, 2, 1, 0, 0);
            __m256 r = _mm256_mask_permutexvar_ps(a, after, up, a);
            __m256i ri = _mm256_mask_permutexvar_epi32(ai, after, up, ai);
            // Then v and its id into lane `at`.
            r = _mm256_mask_mov_ps(r, at, _mm256_set1_ps(v));
            ri = _mm256_mask_mov_epi32(ri, at, _mm256_set1_epi32(int(id)));
            _mm256_store_ps(ls, r);
            _mm256_store_si256(reinterpret_cast<__m256i*>(ld), ri);
            threshold[row] = ls[list_length - 1];
            return;
        }
        float* s = scores + row * list_length;
        uint32_t* d = ids + row * list_length;
        size_t p = list_length - 1;
        for (; p > 0 && s[p - 1] > v; --p) {
            s[p] = s[p - 1];
            d[p] = d[p - 1];
        }
        s[p] = v;
        d[p] = id;
        threshold[row] = s[list_length - 1];
    }

    // Scores of centroids base .. base + 31 for `row` (two halves of 16).
    // m == 1 merges the halves in registers and updates the row's lane-wise
    // minimum once, with blends and plain stores: masked stores cannot
    // forward to the next load of the same row, which stalled every row.
    inline void offer32(size_t row, __m512 v0, __m512 v1, uint32_t base) {
        if (!lane_score) {
            offer(row, v0, base);
            offer(row, v1, base + 16);
            return;
        }
        // Lane l's two candidates: centroids base + l (v0) and base + 16 + l (v1); id0 = base + l.
        const __m512i lane = _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const __m512i id0 = _mm512_add_epi32(_mm512_set1_epi32(int(base)), lane);
        // Per lane the smaller of the two (v1 only if strictly smaller: the lower id wins ties),
        // with its id (mask_add: + 16 in the lanes that took v1, id0 elsewhere).
        const __mmask16 second = _mm512_cmp_ps_mask(v1, v0, _CMP_LT_OQ);
        const __m512 v = _mm512_mask_blend_ps(second, v0, v1);
        const __m512i id = _mm512_mask_add_epi32(id0, second, id0, _mm512_set1_epi32(16));
        // Then into the row's 16 running minima, again only where strictly smaller (earlier
        // centroids win ties).
        float* s = lane_score + row * 16;
        uint32_t* d = lane_id + row * 16;
        const __m512 old = _mm512_load_ps(s);
        const __mmask16 better = _mm512_cmp_ps_mask(v, old, _CMP_LT_OQ);
        _mm512_store_ps(s, _mm512_mask_blend_ps(better, old, v));
        _mm512_store_si512(d, _mm512_mask_blend_epi32(better, _mm512_load_si512(d), id));
    }

    // Scores of centroids base .. base + 15 for `row`: one compare against the row's threshold
    // (the m-th score) sets a bit per lane that may enter the list; an all-zero mask returns at
    // once. Set lanes are inserted in lane order (ctz = lowest set bit); insert() re-checks, as
    // each insert can lower the threshold.
    inline void offer(size_t row, __m512 v, uint32_t base) {
        __mmask16 k = _mm512_cmp_ps_mask(v, _mm512_set1_ps(threshold[row]), _CMP_LT_OQ);
        if (!k)
            return;
        alignas(64) float lane[16];
        _mm512_store_ps(lane, v);
        while (k) {
            const int l = __builtin_ctz(k);
            k &= k - 1;
            insert(row, lane[l], base + uint32_t(l));
        }
    }

    // m <= 8: copies the vector lists to scores and ids. Lane mode: reduces the 16 lane-wise
    // minima into scores and ids (lowest id on ties).
    void finish(size_t rows) {
        if (list_score)
            for (size_t r = 0; r < rows; ++r)
                for (size_t i = 0; i < list_length; ++i)
                    scores[r * list_length + i] = list_score[r * 8 + i],
                                             ids[r * list_length + i] = list_id[r * 8 + i];
        if (!lane_score)
            return;
        for (size_t r = 0; r < rows; ++r) {
            const float* s = lane_score + r * 16;
            const uint32_t* d = lane_id + r * 16;
            size_t best = 0;
            for (size_t l = 1; l < 16; ++l)
                if (s[l] < s[best] || (s[l] == s[best] && d[l] < d[best]))
                    best = l;
            scores[r] = s[best];
            ids[r] = d[best];
        }
    }
};
}  // namespace mars::kernels::nearest::detail
