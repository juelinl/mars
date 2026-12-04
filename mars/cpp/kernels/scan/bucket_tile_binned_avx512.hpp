#pragma once
#include <immintrin.h>
#include <type_traits>
#include "kernels/scan/bucket_tile_partitioned_avx512.hpp"

namespace mars::kernels {
// scan_bucket_tile_partitioned's scores, written straight into (document range, query token) bins
// as they are scored (search/stages/reduce/bins.hpp, ivf_settings::regroup "bins"), with no arena
// run and no later count and scatter. Bins: add(token, doc, score). Each 16-lane group keeps the
// first lane of each document segment with a positive maximum, as the partitioned kernel does. A
// document split across groups or buckets may add one entry per piece, which the reduction
// folds by maximum in any order, so the candidates are the partitioned kernel's.
namespace detail {
// Bins::score_type float: the scores as they are. uint16_t (packed bins):
// min(65535, ceil(score * out.scale)), as Bins::quantize computes it. Packed bins with add_group
// take the whole group from registers, one masked store per document range; other sinks get one
// add() per kept lane.
template <class Bins>
inline void add_kept(Bins& out, size_t token, __mmask16 keep, __m512i id, __m512 s) {
    if (!keep)
        return;
    if constexpr (!std::is_same_v<typename Bins::score_type, float> &&
                  requires { out.add_group(token, keep, id, id); }) {
        // Packed bins: the entries offset | score << 16 built in registers. units: score * scale
        // rounded up (roundscale toward +inf, still float), capped at 65535, then converted to
        // int32 exactly. offset: the ID's low `shift` bits, its place in its document range.
        const __m512i units = _mm512_cvtps_epi32(
            _mm512_min_ps(_mm512_roundscale_ps(_mm512_mul_ps(s, _mm512_set1_ps(out.scale)),
                                               _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC),
                          _mm512_set1_ps(65535.0f)));
        const __m512i offset = _mm512_and_si512(id, _mm512_set1_epi32((1 << out.shift) - 1));
        out.add_group(token, keep, id, _mm512_or_si512(offset, _mm512_slli_epi32(units, 16)));
        return;
    }
    // Float sinks with add_lanes (the dense reduce's lists) take the whole group from registers:
    // the sink stores the kept lanes with one compress per register and no per-lane loop.
    if constexpr (std::is_same_v<typename Bins::score_type, float> &&
                  requires { out.add_lanes(token, keep, id, s); }) {
        out.add_lanes(token, keep, id, s);
        return;
    }
    // Other sinks: compress moves the kept lanes, in lane order, to lanes [0, n) of a register,
    // which is stored to an array whose first n entries go to add() one at a time.
    alignas(64) int lane_ids[16];
    _mm512_store_si512(lane_ids, _mm512_maskz_compress_epi32(keep, id));
    const int n = __builtin_popcount(keep);
    if constexpr (std::is_same_v<typename Bins::score_type, float>) {
        alignas(64) float lane_scores[16];
        _mm512_store_ps(lane_scores, _mm512_maskz_compress_ps(keep, s));
        for (int i = 0; i < n; ++i)
            out.add(token, lane_ids[i], lane_scores[i]);
    } else {  // integer bins without add_group: the packed path's units, one add() per lane
        const __m512 units =
            _mm512_min_ps(_mm512_roundscale_ps(_mm512_mul_ps(s, _mm512_set1_ps(out.scale)),
                                               _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC),
                          _mm512_set1_ps(65535.0f));
        alignas(64) int lane_scores[16];
        _mm512_store_si512(lane_scores,
                           _mm512_maskz_compress_epi32(keep, _mm512_cvtps_epi32(units)));
        for (int i = 0; i < n; ++i)
            out.add(token, lane_ids[i], uint16_t(lane_scores[i]));
    }
}
}  // namespace detail

// The block loop of scan_bucket_tile_partitioned (steps 1-4 there); step 4 hands the kept lanes to
// add_kept.
template <size_t Batch, class Cache, class Bins, bool Scaled = true>
inline void scan_bucket_tile_binned(
    const Cache& cache,
    size_t cid,
    const std::pair<size_t, size_t>* visits,
    const std::vector<std::unique_ptr<mars::rabitq::Lut<float>>>& luts,
    const query_object* queries,
    size_t dim,
    size_t n,
    Bins& out) {
    if (!n)
        return;
    const int* docs = cache.packed_cluster_doc_ids(cid);
    const float* factors = Scaled ? cache.packed_cluster_factors(cid) : nullptr;
    const auto* codes = cache.packed_cluster_codes(cid);
    const size_t stride = cache.code_bytes_per_vector() * 32;
    const uint8_t* tables[Batch];
    __m512 delta[Batch], sum_vl[Batch], cb1[Batch];
    size_t tokens[Batch];
    for (size_t q = 0; q < Batch; ++q) {
        tokens[q] = visits[q].second;
        const auto& lut = *luts[tokens[q]];
        tables[q] = lut.lut();
        delta[q] = _mm512_set1_ps(lut.delta());
        sum_vl[q] = _mm512_set1_ps(lut.sum_vl());
        cb1[q] = _mm512_set1_ps(queries[tokens[q]].cb1_sumq);
    }
    const __m512 zero = _mm512_setzero_ps();
    alignas(64) int32_t accum[Batch * 32];
    for (size_t b = 0; b * 32 < n; ++b) {
        const auto* ptr = codes + b * stride;
        if constexpr (Batch == 1)
            mars::kernels::accumulate_hacc(ptr, tables[0], accum, dim);
        else
            accumulate_hacc_queries<Batch>(ptr, tables, accum, dim);
        const size_t lanes = std::min<size_t>(32, n - b * 32);
        const __mmask16 m0 = lanes >= 16 ? __mmask16(0xffff) : __mmask16((1u << lanes) - 1);
        const __mmask16 m1 =
            lanes > 16 ? __mmask16(lanes >= 32 ? 0xffff : (1u << (lanes - 16)) - 1) : __mmask16(0);
        const __m512i none = _mm512_set1_epi32(-1);
        const __m512i id0 = _mm512_mask_loadu_epi32(none, m0, docs + b * 32),
                      id1 = _mm512_mask_loadu_epi32(none, m1, docs + b * 32 + 16);
        __m512 f0 = _mm512_setzero_ps(), f1 = f0;
        if constexpr (Scaled) {
            f0 = _mm512_maskz_loadu_ps(m0, factors + b * 32);
            f1 = _mm512_maskz_loadu_ps(m1, factors + b * 32 + 16);
        }
        const auto seg0 = detail::id_segments(id0, m0), seg1 = detail::id_segments(id1, m1);
        for (size_t q = 0; q < Batch; ++q) {
            const __m512 ip0 = _mm512_fmadd_ps(
                delta[q], _mm512_cvtepi32_ps(_mm512_load_si512(accum + q * 32)), sum_vl[q]);
            const __m512 ip1 = _mm512_fmadd_ps(
                delta[q], _mm512_cvtepi32_ps(_mm512_load_si512(accum + q * 32 + 16)), sum_vl[q]);
            const __m512 d0 = _mm512_sub_ps(ip0, cb1[q]), d1 = _mm512_sub_ps(ip1, cb1[q]);
            const __m512 s0 = detail::segment_max(Scaled ? _mm512_mul_ps(d0, f0) : d0, seg0);
            const __m512 s1 = detail::segment_max(Scaled ? _mm512_mul_ps(d1, f1) : d1, seg1);
            const __mmask16 k0 = _mm512_mask_cmp_ps_mask(seg0.first, s0, zero, _CMP_GT_OQ);
            const __mmask16 k1 = _mm512_mask_cmp_ps_mask(seg1.first, s1, zero, _CMP_GT_OQ);
            detail::add_kept(out, tokens[q], k0, id0, s0);
            detail::add_kept(out, tokens[q], k1, id1, s1);
        }
    }
}
}  // namespace mars::kernels
