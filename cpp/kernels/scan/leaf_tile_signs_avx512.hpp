#pragma once
// The IVF scan kernel: one leaf's one-bit (sign) codes scored against a tile of 1, 2 or 4 query
// tokens with the 4-bit query (RaBitQ's query precision, one quantization step for the whole
// query: kernels/fastscan/fastscan_bits4_avx512.hpp), each kept match appended to its (document
// range, query token) bin (search/stages/reduce/bins.hpp).
//
// Per 32-token block of the leaf (the FastScan code block), the tile's query tokens share each
// code load:
//   1. accumulate_bits4: the block's integer table sums per query token and block token; the
//      score sum - 7 x dim is an exact integer (below 2^24, so exact in float);
//   2. the block's document IDs as two 16-lane halves, lanes past n masked off (ID -1);
//   3. id_segments, per half: which lanes hold the same document as the lane 1, 2, 4 or 8 later,
//      and each segment's first lane (IDs ascend within a leaf). It depends on the IDs only, so
//      every query token reuses it;
//   4. per query token and half: segment_max moves each segment's maximum (the document's best
//      token in the leaf) into its first lane; the first lanes with a positive maximum are kept,
//      and add_kept appends them to the bins.
// A document split across groups or leaves may add one entry per piece, which the reduction folds
// by maximum in any order.
// Notation: a __m512i or __m512 holds 16 32-bit lanes (int or float); a __mmask16 has one bit per
// lane; an intrinsic with "mask" in its name touches only the lanes whose bit is set (maskz: the
// other lanes become 0).
#include <immintrin.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include "kernels/fastscan/fastscan_bits4_avx512.hpp"

namespace mars::kernels {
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

// Appends a 16-lane group's kept lanes to the bins: the entries offset | score << 16, built in
// registers, one masked store per document range (add_group). units: score * scale rounded up
// (roundscale toward +inf, still float), capped at 65535, then converted to int32 exactly (scale 1
// for the integer scores). offset: the ID's low `shift` bits, its place in its document range.
template <class Bins>
inline void add_kept(Bins& out, size_t token, __mmask16 keep, __m512i id, __m512 s) {
    if (!keep)
        return;
    const __m512i units = _mm512_cvtps_epi32(
        _mm512_min_ps(_mm512_roundscale_ps(_mm512_mul_ps(s, _mm512_set1_ps(out.scale)),
                                           _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC),
                      _mm512_set1_ps(65535.0f)));
    const __m512i offset = _mm512_and_si512(id, _mm512_set1_epi32((1 << out.shift) - 1));
    out.add_group(token, keep, id, _mm512_or_si512(offset, _mm512_slli_epi32(units, 16)));
}
}  // namespace detail

// Scores leaf `cid` (n tokens) for the tile's Batch query tokens (visits[q].second, whose 4-bit
// tables are tables[token]) and appends the kept matches to `out`.
template <size_t Batch, class Cache, class Bins>
inline void scan_leaf_tile_signs(const Cache& cache,
                                 size_t cid,
                                 const std::pair<size_t, size_t>* visits,
                                 const std::vector<bits4_tables>& tables,
                                 size_t dim,
                                 size_t n,
                                 Bins& out) {
    if (!n)
        return;
    const int* docs = cache.packed_leaf_doc_ids(cid);
    const auto* codes = cache.packed_leaf_codes(cid);
    const size_t stride = cache.code_bytes_per_vector() * 32;
    const uint8_t* table[Batch];
    size_t tokens[Batch];
    for (size_t q = 0; q < Batch; ++q) {
        tokens[q] = visits[q].second;
        table[q] = tables[tokens[q]].table.data();
    }
    const __m512 zero = _mm512_setzero_ps(), offset = _mm512_set1_ps(float(7 * dim));
    alignas(64) int32_t accum[Batch * 32];
    for (size_t b = 0; b * 32 < n; ++b) {
        accumulate_bits4<Batch>(codes + b * stride, table, accum, dim);  // 1.
        // 2. Valid-lane masks of the two halves; invalid lanes read ID -1 (no document).
        const size_t lanes = std::min<size_t>(32, n - b * 32);
        const __mmask16 m0 = lanes >= 16 ? __mmask16(0xffff) : __mmask16((1u << lanes) - 1);
        const __mmask16 m1 =
            lanes > 16 ? __mmask16(lanes >= 32 ? 0xffff : (1u << (lanes - 16)) - 1) : __mmask16(0);
        const __m512i none = _mm512_set1_epi32(-1);
        const __m512i id0 = _mm512_mask_loadu_epi32(none, m0, docs + b * 32),
                      id1 = _mm512_mask_loadu_epi32(none, m1, docs + b * 32 + 16);
        const auto seg0 = detail::id_segments(id0, m0), seg1 = detail::id_segments(id1, m1);  // 3.
        for (size_t q = 0; q < Batch; ++q) {
            // 4.
            const __m512 d0 =
                _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_load_si512(accum + q * 32)), offset);
            const __m512 d1 =
                _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_load_si512(accum + q * 32 + 16)), offset);
            const __m512 s0 = detail::segment_max(d0, seg0), s1 = detail::segment_max(d1, seg1);
            const __mmask16 k0 = _mm512_mask_cmp_ps_mask(seg0.first, s0, zero, _CMP_GT_OQ);
            const __mmask16 k1 = _mm512_mask_cmp_ps_mask(seg1.first, s1, zero, _CMP_GT_OQ);
            detail::add_kept(out, tokens[q], k0, id0, s0);
            detail::add_kept(out, tokens[q], k1, id1, s1);
        }
    }
}
}  // namespace mars::kernels
