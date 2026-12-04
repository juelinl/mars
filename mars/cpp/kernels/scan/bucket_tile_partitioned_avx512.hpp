#pragma once
#include <immintrin.h>
#include <cstring>
#include "kernels/scan/bucket_tile_avx512.hpp"

namespace mars::kernels {
// The same scores as scan_bucket_tile over [0, n), without per-pair branches or callbacks: each
// 32-token block is scored with AVX-512 for every tile query token, and positive scores are
// compress-stored straight into the partitioned reduction's arena as one run per query token,
// document IDs strictly ascending. A document with several tokens in the bucket keeps its maximum
// score, as the scalar run.add() does: a segmented suffix maximum over equal IDs (IDs are sorted),
// then only each segment's first lane is kept.
//
// Per 32-token block of the bucket (the FastScan code block), the tile's Batch query tokens
// share each code load:
//   1. accumulate the block's integer table sums: accum[q * 32 + i] for query token q and block
//      token i;
//   2. load the block's document IDs and factors as two 16-lane halves, lanes past n masked off;
//   3. id_segments, per half: which lanes hold the same document as the lane 1, 2, 4 or 8 later,
//      and each segment's first lane. It depends on the IDs only, so every query token reuses it;
//   4. per query token and half: the 16 scores; segment_max moves each segment's maximum into
//      its first lane; the first lanes with a positive maximum are kept, and store_kept appends
//      them to the token's run.
// Notation: a __m512i or __m512 holds 16 32-bit lanes (int or float); a __mmask16 has one bit
// per lane; an intrinsic with "mask" in its name touches only the lanes whose bit is set (maskz:
// the other lanes become 0).
namespace detail {
// eq[k] marks lanes whose ID equals the ID k lanes later (k = 1, 2, 4, 8).
// IDs ascend, so eq[k] at lane i means lanes i..i + k all hold one document.
struct segment_masks {
    __mmask16 eq[4];
    __mmask16 first;
};

inline segment_masks id_segments(__m512i id, __mmask16 valid) {
    segment_masks m;
    const __m512i none = _mm512_set1_epi32(-1);
    for (int step = 0; step < 4; ++step) {
        const int k = 1 << step;
        // alignr(none, id, k) shifts the 32 lanes (id, then none) down by k: later[i] = id[i + k],
        // and -1 past lane 15, which no valid lane equals. The shift is an immediate, hence one
        // case per k.
        __m512i later;
        switch (k) {
            case 1:
                later = _mm512_alignr_epi32(none, id, 1);
                break;
            case 2:
                later = _mm512_alignr_epi32(none, id, 2);
                break;
            case 4:
                later = _mm512_alignr_epi32(none, id, 4);
                break;
            default:
                later = _mm512_alignr_epi32(none, id, 8);
        }
        m.eq[step] = _mm512_mask_cmpeq_epi32_mask(valid, id, later);
    }
    // First lane of each segment: lane 0, or an ID different from the previous lane.
    m.first = valid & __mmask16(~(m.eq[0] << 1));
    return m;
}

// Moves each segment's maximum into its first lane in four doubling steps (k = 1, 2, 4, 8): lane
// i takes max(s[i], s[i + k]) where eq[k] says lane i + k holds the same document, so after step
// k lane i holds the maximum over lanes [i, i + 2k) of its segment. s[i + k] is s shifted down by
// k lanes (alignr with zeros, through bit casts); the zeros shifted in are never taken, as eq is
// false there.
inline __m512 segment_max(__m512 s, const segment_masks& m) {
    s = _mm512_mask_max_ps(s,
                           m.eq[0],
                           s,
                           _mm512_castsi512_ps(_mm512_alignr_epi32(
                               _mm512_setzero_si512(), _mm512_castps_si512(s), 1)));
    s = _mm512_mask_max_ps(s,
                           m.eq[1],
                           s,
                           _mm512_castsi512_ps(_mm512_alignr_epi32(
                               _mm512_setzero_si512(), _mm512_castps_si512(s), 2)));
    s = _mm512_mask_max_ps(s,
                           m.eq[2],
                           s,
                           _mm512_castsi512_ps(_mm512_alignr_epi32(
                               _mm512_setzero_si512(), _mm512_castps_si512(s), 4)));
    s = _mm512_mask_max_ps(s,
                           m.eq[3],
                           s,
                           _mm512_castsi512_ps(_mm512_alignr_epi32(
                               _mm512_setzero_si512(), _mm512_castps_si512(s), 8)));
    return s;
}

// Compress-stores the kept lanes at the run's cursor. IDs ascend, so only the first kept lane can
// repeat the run's last stored document; it is then merged by maximum and cleared from keep
// (keep & (keep - 1) drops the lowest set bit). The registers are spilled to read that one lane.
inline void store_kept(
    int* ids, float* scores, size_t begin, size_t& cursor, __mmask16 keep, __m512i id, __m512 s) {
    if (!keep)
        return;
    if (cursor > begin) {
        const unsigned lane = unsigned(__builtin_ctz(keep));
        alignas(64) int lane_ids[16];
        alignas(64) float lane_scores[16];
        _mm512_store_si512(lane_ids, id);
        _mm512_store_ps(lane_scores, s);
        if (lane_ids[lane] == ids[cursor - 1]) {
            scores[cursor - 1] = std::max(scores[cursor - 1], lane_scores[lane]);
            keep &= __mmask16(keep - 1);
        }
    }
    // The kept lanes' IDs and scores, packed in lane order at the run's cursor.
    _mm512_mask_compressstoreu_epi32(ids + cursor, keep, id);
    _mm512_mask_compressstoreu_ps(scores + cursor, keep, s);
    cursor += size_t(__builtin_popcount(keep));
}
}  // namespace detail

// Arena: reserve(count) returns the first slot; ids.data(), scores.data(); close_run(token,
// begin, end); trim(end) gives back the slots from `end` on (see partitioned_score_runs in
// search/stages/reduce/partitioned.hpp). The tile's runs are moved together after scoring and the
// unused reservation returned. Scaled = false (for microbenchmarks): a constant factor, neither
// loaded nor multiplied, with the same output as factors all 1.
template <size_t Batch, class Cache, class Arena, bool Scaled = true>
inline void scan_bucket_tile_partitioned(
    const Cache& cache,
    size_t cid,
    const std::pair<size_t, size_t>* visits,
    const std::vector<std::unique_ptr<mars::rabitq::Lut<float>>>& luts,
    const query_object* queries,
    size_t dim,
    size_t n,
    Arena& out) {
    if (!n)
        return;
    const int* docs = cache.packed_cluster_doc_ids(cid);
    const float* factors = Scaled ? cache.packed_cluster_factors(cid) : nullptr;
    const auto* codes = cache.packed_cluster_codes(cid);
    const size_t stride = cache.code_bytes_per_vector() * 32;
    const uint8_t* tables[Batch];
    __m512 delta[Batch], sum_vl[Batch], cb1[Batch];
    size_t begin[Batch], cursor[Batch];
    const size_t base = out.reserve(Batch * n);
    for (size_t q = 0; q < Batch; ++q) {
        const size_t token = visits[q].second;
        const auto& lut = *luts[token];
        tables[q] = lut.lut();
        delta[q] = _mm512_set1_ps(lut.delta());
        sum_vl[q] = _mm512_set1_ps(lut.sum_vl());
        cb1[q] = _mm512_set1_ps(queries[token].cb1_sumq);
        begin[q] = cursor[q] = base + q * n;
    }
    int* ids = out.ids.data();
    float* scores = out.scores.data();
    const __m512 zero = _mm512_setzero_ps();
    alignas(64) int32_t accum[Batch * 32];
    for (size_t b = 0; b * 32 < n; ++b) {
        const auto* ptr = codes + b * stride;
        // 1. The block's sums: 32 int32 per query token, 64-byte aligned for step 4's loads.
        if constexpr (Batch == 1)
            mars::kernels::accumulate_hacc(ptr, tables[0], accum, dim);
        else
            accumulate_hacc_queries<Batch>(ptr, tables, accum, dim);
        // 2. m0, m1: the valid lanes of the block's tokens 0-15 and 16-31 (token index < n).
        const size_t lanes = std::min<size_t>(32, n - b * 32);
        const __mmask16 m0 = lanes >= 16 ? __mmask16(0xffff) : __mmask16((1u << lanes) - 1);
        const __mmask16 m1 =
            lanes > 16 ? __mmask16(lanes >= 32 ? 0xffff : (1u << (lanes - 16)) - 1) : __mmask16(0);
        // Invalid lanes read as -1, which no document ID equals. A masked load reads memory for
        // the set lanes only, so nothing past the bucket's last token.
        const __m512i none = _mm512_set1_epi32(-1);
        const __m512i id0 = _mm512_mask_loadu_epi32(none, m0, docs + b * 32),
                      id1 = _mm512_mask_loadu_epi32(none, m1, docs + b * 32 + 16);
        __m512 f0 = _mm512_setzero_ps(), f1 = f0;
        if constexpr (Scaled) {
            f0 = _mm512_maskz_loadu_ps(m0, factors + b * 32);
            f1 = _mm512_maskz_loadu_ps(m1, factors + b * 32 + 16);
        }
        // 3. the document segments of each half, for every query token below.
        const auto seg0 = detail::id_segments(id0, m0), seg1 = detail::id_segments(id1, m1);
        for (size_t q = 0; q < Batch; ++q) {
            // 4. As the scalar kernel: fma(delta, acc, sum_vl), then (ip - cb1) * factor; acc is
            //    token q's 32 integer sums, read as two halves of 16 and converted to float.
            const __m512 ip0 = _mm512_fmadd_ps(
                delta[q], _mm512_cvtepi32_ps(_mm512_load_si512(accum + q * 32)), sum_vl[q]);
            const __m512 ip1 = _mm512_fmadd_ps(
                delta[q], _mm512_cvtepi32_ps(_mm512_load_si512(accum + q * 32 + 16)), sum_vl[q]);
            // Nonpositive scores never exceed a positive maximum, so a segment is
            // kept exactly when its maximum is positive.
            const __m512 d0 = _mm512_sub_ps(ip0, cb1[q]), d1 = _mm512_sub_ps(ip1, cb1[q]);
            const __m512 s0 = detail::segment_max(Scaled ? _mm512_mul_ps(d0, f0) : d0, seg0);
            const __m512 s1 = detail::segment_max(Scaled ? _mm512_mul_ps(d1, f1) : d1, seg1);
            // Kept: the segments' first lanes (the compare's mask) whose maximum is > 0.
            const __mmask16 k0 = _mm512_mask_cmp_ps_mask(seg0.first, s0, zero, _CMP_GT_OQ);
            const __mmask16 k1 = _mm512_mask_cmp_ps_mask(seg1.first, s1, zero, _CMP_GT_OQ);
            detail::store_kept(ids, scores, begin[q], cursor[q], k0, id0, s0);
            detail::store_kept(ids, scores, begin[q], cursor[q], k1, id1, s1);
        }
    }
    // Token q's run had n slots reserved at base + q * n: move the runs together, return the rest.
    size_t next = base;
    for (size_t q = 0; q < Batch; ++q) {
        const size_t kept = cursor[q] - begin[q];
        if (begin[q] != next) {
            std::memmove(ids + next, ids + begin[q], kept * sizeof(int));
            std::memmove(scores + next, scores + begin[q], kept * sizeof(float));
        }
        out.close_run(visits[q].second, next, next + kept);
        next += kept;
    }
    out.trim(next);
}
}  // namespace mars::kernels
