#pragma once
// The fused bins16 reduction kernel (search/stages/reduce/bins.cpp): one pass over a (range,
// query token) slice of packed entries (offset | integer score << 16) that keeps one 64-bit state
// per document of the range:
//   bits  0..31  the running sum (int32): base, then for each token seen its maximum + the
//                token's shift
//   bits 32..47  the maximum so far of the token being summed
//   bits 48..63  that token's stamp (token + 1; 0: the document is untouched in this range)
// A document's first entry of token q (stamp != q + 1) adds score + shift and starts q's
// maximum; its first entry in the range also starts the sum from base and appends its offset to
// `documents`. A later entry of q above the maximum adds the difference. So no per-token pass
// sums and clears maxima (max_update.hpp's sum_and_clear): the stamp tells a stale maximum from
// the current token's. Every term is an integer and the sums stay below 2^24, so the sums are
// exact and equal the scatter kernels' maxima summed in token order, and documents are appended
// in the same order (first touches in entry order, token by token). `pairs` counts first entries
// per token, the unique (document, token) pairs. States must be 0 on entry for untouched
// documents; the caller clears them after.
//
// The AVX-512 kernel (AVX512F and CD) needs one gather and one scatter per entry (two 8-lane
// 64-bit ones per 16 entries), where the scatter kernels need about three of each: the maximum,
// then the sum and the maximum again.
#include <cstddef>
#include <cstdint>
#if defined(__AVX512F__) && defined(__AVX512CD__)
#include <immintrin.h>
#endif
namespace mars::kernels::reduce {
// Packs a state: the sum in bits 0-31, the maximum in 32-47, the stamp in 48-63.
inline uint64_t fused_state(int32_t sum, uint32_t maximum, uint32_t stamp) {
    return uint64_t(uint32_t(sum)) | uint64_t(maximum | stamp << 16) << 32;
}

// The state's sum as the scatter kernels' float sum (exact: |sum| < 2^24).
inline float fused_sum(uint64_t state) {
    return float(int32_t(uint32_t(state)));
}

// The scalar reference; returns the number of offsets appended to `documents`.
inline size_t fused_update_scalar(const uint32_t* packed,
                                  size_t count,
                                  uint64_t* state,
                                  uint32_t stamp,
                                  int32_t add,
                                  int32_t base,
                                  int* documents,
                                  size_t& pairs) {
    size_t appended = 0;
    for (size_t j = 0; j < count; ++j) {
        const uint32_t offset = packed[j] & 0xffff, score = packed[j] >> 16;
        const uint64_t s = state[offset];
        int32_t sum = int32_t(uint32_t(s));
        uint32_t maximum = uint32_t(s >> 32) & 0xffff;
        const uint32_t seen = uint32_t(s >> 48);
        if (seen != stamp) {
            if (!seen)
                sum = base, documents[appended++] = int(offset);
            sum += int32_t(score) + add;
            maximum = score;
            ++pairs;
        } else if (score > maximum) {
            sum += int32_t(score - maximum);
            maximum = score;
        }
        state[offset] = fused_state(sum, maximum, stamp);
    }
    return appended;
}
#if defined(__AVX512F__) && defined(__AVX512CD__)
#define MARS_FUSED_AVX512 1

// The scalar kernel on 16 entries at a time, one register lane per entry. Per group:
//   1. load the 16 packed entries and split them into offsets and scores;
//   2. find the lanes whose document repeats an earlier lane of the group; they wait for that
//      lane's write;
//   3. gather the ready lanes' 64-bit states (two 8-lane gathers: a 512-bit register holds 8
//      64-bit values) and split them into 32-bit sums and (maximum | stamp << 16) words, 16
//      lanes each;
//   4. update every lane at once, the scalar if / else as masks and blends (no branch per entry);
//   5. scatter the states back and append first touches to `documents`;
//   6. repeat 3-5 for the waiting lanes (passes as in max_update_groups_avx512), so a repeat
//      sees its earlier lane's state and first touches all come from the first pass, in lane
//      order.
// Notation: a __m512i holds 16 32-bit lanes (or 8 64-bit); a __mmask16 has one bit per lane; an
// intrinsic with "mask" in its name touches only the lanes whose bit is set.
inline size_t fused_update_avx512(const uint32_t* packed,
                                  size_t count,
                                  uint64_t* state,
                                  uint32_t stamp,
                                  int32_t add,
                                  int32_t base,
                                  int* documents,
                                  size_t& pairs) {
    // Constants, the same value in all 16 lanes (set1).
    const __m512i low = _mm512_set1_epi32(0xffff), zero = _mm512_setzero_si512();
    const __m512i stamp_v = _mm512_set1_epi32(int(stamp)),
                  tag = _mm512_set1_epi32(int(stamp << 16));
    const __m512i add_v = _mm512_set1_epi32(add), base_v = _mm512_set1_epi32(base);
    // Shuffle patterns for permutex2var(a, index, b): output lane i takes 32-bit word index[i] of
    // the 32 words a then b. A gathered state is two 32-bit words, the sum (even word), then
    // maximum | stamp << 16 (odd word). With a = the states of lanes 0-7 and b = lanes 8-15,
    // `even` collects the 16 sums and `odd` the 16 maximum | stamp words.
    const __m512i even =
        _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd =
        _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
    // And back, with a = the 16 sums and b = the 16 maximum | stamp words: `first` interleaves
    // lanes 0-7 into 8 64-bit states (sum, word), `second` lanes 8-15.
    const __m512i first = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    const __m512i second =
        _mm512_setr_epi32(8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
    // The 64-bit gather and scatter's element type.
    long long* table = reinterpret_cast<long long*>(state);
    size_t appended = 0;
    for (size_t j = 0; j + 16 <= count; j += 16) {
        // 1. 16 entries: the offset in the low 16 bits, the score in the high 16.
        const __m512i entries = _mm512_loadu_si512(packed + j);
        const __m512i offsets = _mm512_and_si512(entries, low),
                      score = _mm512_srli_epi32(entries, 16);
        // The offsets as two halves of 8, the index vectors of the 8-lane 64-bit gathers and
        // scatters (the low half is a free reinterpretation, the high half an extract).
        const __m256i lo = _mm512_castsi512_si256(offsets),
                      hi = _mm512_extracti64x4_epi64(offsets, 1);
        // 2. conflict (AVX512CD): lane i gets a bit for each earlier lane with the same offset.
        //    A lane with any bit set is pending; the others are ready now.
        const __m512i conflicts = _mm512_conflict_epi32(offsets);
        __mmask16 pending = _mm512_test_epi32_mask(conflicts, conflicts);
        __mmask16 ready = __mmask16(~pending);
        for (;;) {
            // 3. Gather: ready lane i reads the 8-byte state at table + offset[i] * 8; the
            //    others read 0.
            const __m512i a = _mm512_mask_i32gather_epi64(zero, __mmask8(ready), lo, table, 8);
            const __m512i b = _mm512_mask_i32gather_epi64(zero, __mmask8(ready >> 8), hi, table, 8);
            // Split: the 16 sums, the 16 maximum | stamp words, each word's maximum and stamp.
            const __m512i sum = _mm512_permutex2var_epi32(a, even, b);
            const __m512i top = _mm512_permutex2var_epi32(a, odd, b);
            const __m512i maximum = _mm512_and_si512(top, low), seen = _mm512_srli_epi32(top, 16);
            // 4. The scalar kernel's conditions as lane masks (compare = one bit per lane):
            //    same:  the state's stamp is this token's (a repeat of the token: seen == stamp)
            //    fresh: the document is untouched in this range (seen == 0)
            const __mmask16 same = _mm512_mask_cmpeq_epi32_mask(ready, seen, stamp_v);
            const __mmask16 fresh = _mm512_mask_cmpeq_epi32_mask(ready, seen, zero);
            // What the sum gains, computed both ways and picked per lane (blend(m, x, y): y where
            // m is set, else x). First entry of the token: score + shift; repeat:
            // max(score - maximum, 0), the raise if any.
            const __m512i delta =
                _mm512_mask_blend_epi32(same,
                                        _mm512_add_epi32(score, add_v),
                                        _mm512_max_epi32(_mm512_sub_epi32(score, maximum), zero));
            // The new sum: from base for a fresh document, else from the state's sum.
            const __m512i sums =
                _mm512_add_epi32(_mm512_mask_blend_epi32(fresh, sum, base_v), delta);
            // The new word: the token's maximum (the score for a first entry, max(maximum, score)
            // for a repeat), with this token's stamp in the high 16 bits (or with tag).
            const __m512i tops = _mm512_or_si512(
                _mm512_mask_blend_epi32(same, score, _mm512_max_epu32(maximum, score)), tag);
            // 5. Scatter: lane i writes its new state to table + offset[i] * 8, re-interleaved
            //    into (sum, word) pairs. Every ready lane is written, unchanged states too:
            //    masking out the unchanged repeats makes the reduction slower.
            _mm512_mask_i32scatter_epi64(
                table, __mmask8(ready), lo, _mm512_permutex2var_epi32(sums, first, tops), 8);
            _mm512_mask_i32scatter_epi64(
                table, __mmask8(ready >> 8), hi, _mm512_permutex2var_epi32(sums, second, tops), 8);
            // The fresh lanes' offsets, packed in lane order, appended to `documents`.
            _mm512_mask_compressstoreu_epi32(documents + appended, fresh, offsets);
            appended += size_t(__builtin_popcount(fresh));
            pairs += size_t(__builtin_popcount(ready & ~same));  // first entries of the token
            // 6. The next pass: the pending lanes none of whose equal earlier lanes is still
            //    pending (testn: conflict bits & pending == 0).
            if (!pending)
                break;
            ready = pending & _mm512_testn_epi32_mask(conflicts, _mm512_set1_epi32(int(pending)));
            pending &= __mmask16(~ready);
        }
    }
    const size_t j = count - count % 16;  // the last n % 16 entries: the scalar kernel
    return appended +
           fused_update_scalar(
               packed + j, count - j, state, stamp, add, base, documents + appended, pairs);
}
#endif
// The fused kernel for the build's instruction set; returns the offsets appended to `documents`.
inline size_t fused_update(const uint32_t* packed,
                           size_t count,
                           uint64_t* state,
                           uint32_t stamp,
                           int32_t add,
                           int32_t base,
                           int* documents,
                           size_t& pairs) {
#ifdef MARS_FUSED_AVX512
    return fused_update_avx512(packed, count, state, stamp, add, base, documents, pairs);
#else
    return fused_update_scalar(packed, count, state, stamp, add, base, documents, pairs);
#endif
}

// The same reduction with a 32-bit state per document, for scores <= 1023 (the entry's score in
// bits 16-25) and sums within [0, 65535]:
//   bits  0..15  the running sum: base, then for each token seen its maximum + the token's shift
//   bits 16..25  the maximum so far of the token being summed, aligned with the entry's score, so
//                maxima compare and combine on masked words
//   bits 26..31  that token's index (0..63: queries of up to 64 tokens)
// 0 means untouched in this range: a touched document's maximum is >= 1. The caller picks `base`
// so that every sum stays within 16 bits and >= 0 (bins.cpp), and reads a sum as its low 16 bits
// minus base. Documents, sums and pairs are those of fused_update.
inline uint32_t fused_state32(uint32_t sum, uint32_t score_bits, uint32_t token) {
    return sum | score_bits | token << 26;
}

inline size_t fused_update32_scalar(const uint32_t* packed,
                                    size_t count,
                                    uint32_t* state,
                                    uint32_t token,
                                    int32_t add,
                                    uint32_t base,
                                    int* documents,
                                    size_t& pairs) {
    size_t appended = 0;
    for (size_t j = 0; j < count; ++j) {
        const uint32_t offset = packed[j] & 0xffff, score = packed[j] & 0xffff0000u;
        const uint32_t s = state[offset], maximum = s & 0x03ff0000u;
        if (!s || s >> 26 != token) {
            if (!s)
                documents[appended++] = int(offset);
            const uint32_t sum = s ? s & 0xffff : base;
            state[offset] =
                fused_state32(uint32_t(int32_t(sum) + int32_t(score >> 16) + add), score, token);
            ++pairs;
        } else if (score > maximum) {
            state[offset] = fused_state32((s & 0xffff) + ((score - maximum) >> 16), score, token);
        }
    }
    return appended;
}
#ifdef MARS_FUSED_AVX512
// The 64-bit kernel's steps on 16 lanes, with one 32-bit gather and one scatter per group.
inline size_t fused_update32_avx512(const uint32_t* packed,
                                    size_t count,
                                    uint32_t* state,
                                    uint32_t token,
                                    int32_t add,
                                    uint32_t base,
                                    int* documents,
                                    size_t& pairs) {
    const __m512i low = _mm512_set1_epi32(0xffff), zero = _mm512_setzero_si512();
    const __m512i score_mask = _mm512_set1_epi32(int(0xffff0000u)),
                  max_mask = _mm512_set1_epi32(0x03ff0000);
    const __m512i token_v = _mm512_set1_epi32(int(token)),
                  tag = _mm512_set1_epi32(int(token << 26));
    const __m512i add_v = _mm512_set1_epi32(add), base_v = _mm512_set1_epi32(int(base));
    int* table = reinterpret_cast<int*>(state);
    size_t appended = 0;
    for (size_t j = 0; j + 16 <= count; j += 16) {
        // 1. The offsets, and the scores left in place (bits 16-25).
        const __m512i entries = _mm512_loadu_si512(packed + j);
        const __m512i offsets = _mm512_and_si512(entries, low),
                      score = _mm512_and_si512(entries, score_mask);
        // 2. Lanes repeating an earlier lane's document wait for its write.
        const __m512i conflicts = _mm512_conflict_epi32(offsets);
        __mmask16 pending = _mm512_test_epi32_mask(conflicts, conflicts);
        __mmask16 ready = __mmask16(~pending);
        for (;;) {
            // 3. The ready lanes' states; fresh: untouched in this range; same: a repeat of the
            //    token (a touched state with this token's index).
            const __m512i s = _mm512_mask_i32gather_epi32(zero, ready, offsets, table, 4);
            const __mmask16 fresh = _mm512_mask_cmpeq_epi32_mask(ready, s, zero);
            const __mmask16 same = __mmask16(ready & ~fresh) &
                                   _mm512_cmpeq_epi32_mask(_mm512_srli_epi32(s, 26), token_v);
            const __m512i maximum = _mm512_and_si512(s, max_mask);
            const __m512i top = _mm512_max_epu32(score, maximum);
            // 4. First entry of the token: score + shift; repeat: the raise (top - maximum) >> 16.
            const __m512i delta =
                _mm512_mask_blend_epi32(same,
                                        _mm512_add_epi32(_mm512_srli_epi32(score, 16), add_v),
                                        _mm512_srli_epi32(_mm512_sub_epi32(top, maximum), 16));
            const __m512i sums = _mm512_add_epi32(
                _mm512_mask_blend_epi32(fresh, _mm512_and_si512(s, low), base_v), delta);
            const __m512i word = _mm512_or_si512(
                _mm512_or_si512(sums, _mm512_mask_blend_epi32(same, score, top)), tag);
            // 5. Scatter, and append first touches to `documents`.
            _mm512_mask_i32scatter_epi32(table, ready, offsets, word, 4);
            _mm512_mask_compressstoreu_epi32(documents + appended, fresh, offsets);
            appended += size_t(__builtin_popcount(fresh));
            pairs += size_t(__builtin_popcount(ready & ~same));  // first entries of the token
            // 6. The next pass: pending lanes whose equal earlier lanes are all done.
            if (!pending)
                break;
            ready = pending & _mm512_testn_epi32_mask(conflicts, _mm512_set1_epi32(int(pending)));
            pending &= __mmask16(~ready);
        }
    }
    const size_t j = count - count % 16;  // the last n % 16 entries: the scalar kernel
    return appended +
           fused_update32_scalar(
               packed + j, count - j, state, token, add, base, documents + appended, pairs);
}
#endif
inline size_t fused_update32(const uint32_t* packed,
                             size_t count,
                             uint32_t* state,
                             uint32_t token,
                             int32_t add,
                             uint32_t base,
                             int* documents,
                             size_t& pairs) {
#ifdef MARS_FUSED_AVX512
    return fused_update32_avx512(packed, count, state, token, add, base, documents, pairs);
#else
    return fused_update32_scalar(packed, count, state, token, add, base, documents, pairs);
#endif
}
}  // namespace mars::kernels::reduce
