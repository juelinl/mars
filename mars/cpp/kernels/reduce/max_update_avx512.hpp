#pragma once
// AVX-512 accumulation kernels of the reduction (max_update.hpp): gather and scatter with
// AVX512CD conflict detection. Needs AVX512F and AVX512CD; max_update.hpp includes it only when
// the build targets them. Each kernel is its scalar reference (max_update_scalar.hpp) on 16
// entries at a time, one register lane per entry.
// Notation: a __m512i or __m512 holds 16 32-bit lanes (int or float); a __mmask16 has one bit
// per lane; an intrinsic with "mask" in its name touches only the lanes whose bit is set.
// gather(offsets, base, 4): lane i loads the float at base[offsets[i]] (4: bytes per element);
// scatter is the store counterpart; a compress store writes the set lanes packed together, in
// lane order, to consecutive memory.
#include <immintrin.h>
#include <cstddef>
#include <cstdint>
#include "kernels/reduce/max_update_scalar.hpp"

namespace mars::kernels::reduce {
// 16 IDs as int32 lanes: int as is, uint16_t zero-extended.
inline __m512i load_ids(const int* ids) {
    return _mm512_loadu_si512(ids);
}

inline __m512i load_ids(const uint16_t* ids) {
    return _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids)));
}

// The 16-entry groups of [0, n - n % 16); load(j, offsets, scores) reads group j's range offsets
// and scores. Per group: gather the maxima, max, scatter back; lanes whose maximum was zero are
// compress-stored in lane (entry) order. Offsets repeated within the group (AVX512CD conflict
// bits: equal earlier lanes) are resolved in passes, each taking the lanes with no equal lane
// still pending. A repeat never sees a zero maximum, since its first occurrence was written in
// an earlier pass, so first touches all come from the first pass, in lane order.
//   1. conflict: find the lanes whose offset repeats an earlier lane's. They are pending: their
//      gather would read the maximum before the earlier lane's scatter writes it;
//   2. the other (ready) lanes: gather their maxima, mark those that read 0 (fresh: the
//      document's first touch), scatter max(old, score) back, append the fresh offsets to
//      `touched`;
//   3. passes over the pending lanes, each taking those whose equal earlier lanes are all
//      written: gather, max, scatter (none is fresh: the first pass wrote a nonzero maximum).
// With no repeat in the group, the common case, step 2 runs unmasked and step 3 is skipped.
template <class Load>
inline size_t max_update_groups_avx512(size_t n, float* maxima, int* touched, Load&& load) {
    const __m512 zero = _mm512_setzero_ps();
    size_t m = 0;
    for (size_t j = 0; j + 16 <= n; j += 16) {
        __m512i offsets;
        __m512 score;
        load(j, offsets, score);
        // 1. Lane i gets bit l set for each earlier lane l < i with the same offset; a lane with
        //    any bit set is pending.
        const __m512i conflicts = _mm512_conflict_epi32(offsets);
        __mmask16 pending =
            _mm512_test_epi32_mask(conflicts, conflicts);  // lanes with an equal earlier lane
        if (!pending) {  // the common case: 16 distinct offsets, unmasked
            // 2. lane i: old = maxima[offsets[i]]; maxima[offsets[i]] = max(old, score[i]).
            const __m512 old = _mm512_i32gather_ps(offsets, maxima, 4);
            const __mmask16 fresh = _mm512_cmp_ps_mask(old, zero, _CMP_EQ_OQ);
            _mm512_i32scatter_ps(maxima, offsets, _mm512_max_ps(old, score), 4);
            // The fresh lanes' offsets, in lane order.
            _mm512_mask_compressstoreu_epi32(touched + m, fresh, offsets);
            m += size_t(__builtin_popcount(fresh));
            continue;
        }
        // 2. As above on the ready lanes only; the others gather 0 and are never written.
        __mmask16 ready = __mmask16(~pending);
        const __m512 old = _mm512_mask_i32gather_ps(zero, ready, offsets, maxima, 4);
        const __mmask16 fresh = _mm512_mask_cmp_ps_mask(ready, old, zero, _CMP_EQ_OQ);
        _mm512_mask_i32scatter_ps(maxima, ready, offsets, _mm512_max_ps(old, score), 4);
        _mm512_mask_compressstoreu_epi32(touched + m, fresh, offsets);
        m += size_t(__builtin_popcount(fresh));
        while (pending) {  // repeats: lanes whose equal earlier lanes are all done
            // 3. testn: the pending lanes none of whose conflict bits is a pending lane
            //    (conflicts & pending == 0), with the pending mask broadcast to every lane.
            const __m512i blocked = _mm512_set1_epi32(int(pending));
            ready = pending & _mm512_testn_epi32_mask(conflicts, blocked);
            const __m512 again = _mm512_mask_i32gather_ps(zero, ready, offsets, maxima, 4);
            _mm512_mask_i32scatter_ps(maxima, ready, offsets, _mm512_max_ps(again, score), 4);
            pending &= __mmask16(~ready);
        }
    }
    return m;
}

template <class Id>
inline size_t max_update_avx512(
    const Id* ids, const float* scores, size_t n, int lo, float* maxima, int* touched) {
    const __m512i base = _mm512_set1_epi32(lo);
    const size_t m = max_update_groups_avx512(
        n, maxima, touched, [&](size_t j, __m512i& offsets, __m512& score) {
            // document - lo: the offset within the range.
            offsets = _mm512_sub_epi32(load_ids(ids + j), base);
            score = _mm512_loadu_ps(scores + j);
        });
    const size_t j = n - n % 16;
    return m + max_update_scalar(ids + j, scores + j, n - j, lo, maxima, touched + m);
}

inline size_t max_update_packed_avx512(const uint32_t* packed,
                                       size_t n,
                                       float* maxima,
                                       int* touched) {
    const __m512i low = _mm512_set1_epi32(0xffff);
    const size_t m = max_update_groups_avx512(
        n, maxima, touched, [&](size_t j, __m512i& offsets, __m512& score) {
            // 16 packed entries: the offset in the low 16 bits, the integer score in the high 16
            // (shifted down, then converted to float).
            const __m512i entries = _mm512_loadu_si512(packed + j);
            offsets = _mm512_and_si512(entries, low);
            score = _mm512_cvtepi32_ps(_mm512_srli_epi32(entries, 16));
        });
    const size_t j = n - n % 16;
    return m + max_update_packed_scalar(packed + j, n - j, maxima, touched + m);
}

// Touched offsets are distinct, so there are no conflicts. Per 16 touched offsets: gather each
// lane's sum and maximum; fresh: lanes whose sum is still 0 (the document's first token in the
// range); scatter the new sums and 0 to the maxima, append the fresh offsets to `documents`.
inline size_t sum_and_clear_shifted_avx512(const int* touched,
                                           size_t m,
                                           float* maxima,
                                           float* sums,
                                           int* documents,
                                           float add,
                                           float base) {
    const __m512 zero = _mm512_setzero_ps(), add_v = _mm512_set1_ps(add),
                 base_v = _mm512_set1_ps(base);
    size_t d = 0, i = 0;
    for (; i + 16 <= m; i += 16) {
        const __m512i offsets = _mm512_loadu_si512(touched + i);
        const __m512 sum = _mm512_i32gather_ps(offsets, sums, 4);
        const __m512 max = _mm512_i32gather_ps(offsets, maxima, 4);
        const __mmask16 fresh = _mm512_cmp_ps_mask(sum, zero, _CMP_EQ_OQ);
        // blend(m, x, y): y where m is set, else x. A fresh document starts from base, then every
        // lane adds max + add.
        const __m512 start = _mm512_mask_blend_ps(fresh, sum, base_v);
        _mm512_i32scatter_ps(sums, offsets, _mm512_add_ps(start, _mm512_add_ps(max, add_v)), 4);
        _mm512_i32scatter_ps(maxima, offsets, zero, 4);
        _mm512_mask_compressstoreu_epi32(documents + d, fresh, offsets);
        d += size_t(__builtin_popcount(fresh));
    }
    return d +
           sum_and_clear_shifted_scalar(touched + i, m - i, maxima, sums, documents + d, add, base);
}

// The same without the shift: a fresh document's sum starts from 0 (no base, no add).
inline size_t sum_and_clear_avx512(
    const int* touched, size_t m, float* maxima, float* sums, int* documents) {
    const __m512 zero = _mm512_setzero_ps();
    size_t d = 0, i = 0;
    for (; i + 16 <= m; i += 16) {
        const __m512i offsets = _mm512_loadu_si512(touched + i);
        const __m512 sum = _mm512_i32gather_ps(offsets, sums, 4);
        const __m512 max = _mm512_i32gather_ps(offsets, maxima, 4);
        const __mmask16 fresh = _mm512_cmp_ps_mask(sum, zero, _CMP_EQ_OQ);
        _mm512_i32scatter_ps(sums, offsets, _mm512_add_ps(sum, max), 4);
        _mm512_i32scatter_ps(maxima, offsets, zero, 4);
        _mm512_mask_compressstoreu_epi32(documents + d, fresh, offsets);
        d += size_t(__builtin_popcount(fresh));
    }
    return d + sum_and_clear_scalar(touched + i, m - i, maxima, sums, documents + d);
}
}  // namespace mars::kernels::reduce
