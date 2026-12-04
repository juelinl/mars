#pragma once
// The IVF scan over one-bit (sign) codes, one implementation for both query precisions
// (ivf_settings::scan_query_bits 1 and 4). They differ only in how a 32-token block is scored;
// every later step is shared.
//   Bits 1: the query's signs; accumulate_bits1 counts sign matches with 8-bit tables,
//           score = matches - dim / 2.
//   Bits 4: RaBitQ's 4-bit query; accumulate_bits4 sums 4-bit levels with 8-bit tables,
//           score = sum - 7 * dim.
// With the default one step per query (scan_query_scale query, make_bits4_query_tables), both
// scores are exact integers in one unit for every query token and no factor is applied. So the
// binned (bins and bins16 at scale 1), partitioned (csr) and per-token-run (merge, dense) outputs,
// the integer top-k selection and the fused reduction behave the same for both. Scaled:
// RaBitQ's per-token step (scan_query_scale token, 4-bit only) multiplies each token's scores by
// its score_scale. Factored: also by the codes' stored factors, for bundles that store them.
// Every score is a segment maximum per document (IDs are sorted within a bucket), kept when
// positive.
#include <immintrin.h>
#include <cstring>
#include <type_traits>
#include <vector>
#include "kernels/fastscan/fastscan_bits1_avx512.hpp"
#include "kernels/fastscan/fastscan_bits4_avx512.hpp"
#include "kernels/scan/bucket_tile_binned_avx512.hpp"
#include "kernels/scan/bucket_tile_partitioned_avx512.hpp"

namespace mars::kernels {
namespace detail {
// A query token's 8-bit tables: a one-bit token's match tables (any byte container) or a 4-bit
// token's bits4_tables.
template <class Table>
inline const uint8_t* sign_table(const Table& t) {
    return t.data();
}

inline const uint8_t* sign_table(const bits4_tables& t) {
    return t.table.data();
}

// The per-token score scale: 1 for a one-bit token.
template <class Table>
inline float sign_scale(const Table&) {
    return 1.0f;
}

inline float sign_scale(const bits4_tables& t) {
    return t.score_scale;
}

// The integer sums of one 32-token block for each of the Batch query tokens.
template <unsigned Bits, size_t Batch>
inline void sign_accumulate(const uint8_t* codes,
                            const uint8_t* const* tables,
                            int32_t* accum,
                            size_t dim) {
    static_assert(Bits == 1 || Bits == 4, "sign-code scan: 1- or 4-bit query");
    if constexpr (Bits == 1)
        accumulate_bits1<Batch>(codes, tables, accum, dim);
    else
        accumulate_bits4<Batch>(codes, tables, accum, dim);
}

// The offset a block sum is reduced by: dim / 2 for the one-bit query, 7 * dim for the 4-bit.
template <unsigned Bits>
inline float sign_offset(size_t dim) {
    return Bits == 1 ? float(dim / 2) : float(7 * dim);
}

// The block loop shared by every output: calls keep(q, mask, ids, scores) for each tile token
// and 16-lane half. Steps as in scan_bucket_tile_partitioned: 1. sign_accumulate's integer sums per
// query token and block token; 2. the block's IDs and factors as two masked 16-lane halves;
// 3. id_segments; 4. per token and half: score = (sum - offset) [* scale] [* factor],
// segment_max, the segments' first lanes above 0, keep().
template <unsigned Bits,
          size_t Batch,
          bool Scaled,
          bool Factored,
          class Cache,
          class Tables,
          class Keep>
inline void sign_blocks(const Cache& cache,
                        size_t cid,
                        const std::pair<size_t, size_t>* visits,
                        const Tables& tables,
                        size_t dim,
                        size_t n,
                        Keep&& keep) {
    const int* docs = cache.packed_cluster_doc_ids(cid);
    const float* factors = nullptr;
    if constexpr (Factored)
        factors = cache.packed_cluster_factors(cid);  // test caches may not have factors
    const auto* codes = cache.packed_cluster_codes(cid);
    const size_t stride = cache.code_bytes_per_vector() * 32;
    const uint8_t* table[Batch];
    __m512 scale[Batch];
    for (size_t q = 0; q < Batch; ++q) {
        table[q] = sign_table(tables[visits[q].second]);
        scale[q] = _mm512_set1_ps(sign_scale(tables[visits[q].second]));
    }
    const __m512 zero = _mm512_setzero_ps(), offset = _mm512_set1_ps(sign_offset<Bits>(dim));
    alignas(64) int32_t accum[Batch * 32];
    for (size_t b = 0; b * 32 < n; ++b) {
        sign_accumulate<Bits, Batch>(codes + b * stride, table, accum, dim);  // 1.
        // 2. Valid-lane masks of the two halves; invalid lanes read ID -1 (no document), factor 0.
        const size_t lanes = std::min<size_t>(32, n - b * 32);
        const __mmask16 m0 = lanes >= 16 ? __mmask16(0xffff) : __mmask16((1u << lanes) - 1);
        const __mmask16 m1 =
            lanes > 16 ? __mmask16(lanes >= 32 ? 0xffff : (1u << (lanes - 16)) - 1) : __mmask16(0);
        const __m512i none = _mm512_set1_epi32(-1);
        const __m512i id0 = _mm512_mask_loadu_epi32(none, m0, docs + b * 32),
                      id1 = _mm512_mask_loadu_epi32(none, m1, docs + b * 32 + 16);
        __m512 f0 = _mm512_setzero_ps(), f1 = f0;
        if constexpr (Factored) {
            f0 = _mm512_maskz_loadu_ps(m0, factors + b * 32);
            f1 = _mm512_maskz_loadu_ps(m1, factors + b * 32 + 16);
        }
        const auto seg0 = id_segments(id0, m0), seg1 = id_segments(id1, m1);  // 3.
        for (size_t q = 0; q < Batch; ++q) {
            // 4. Integer sums below 2^24 convert exactly, so the difference is exact before any
            //    scale.
            __m512 d0 =
                _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_load_si512(accum + q * 32)), offset);
            __m512 d1 =
                _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_load_si512(accum + q * 32 + 16)), offset);
            if constexpr (Scaled)
                d0 = _mm512_mul_ps(d0, scale[q]), d1 = _mm512_mul_ps(d1, scale[q]);
            if constexpr (Factored)
                d0 = _mm512_mul_ps(d0, f0), d1 = _mm512_mul_ps(d1, f1);
            const __m512 s0 = segment_max(d0, seg0), s1 = segment_max(d1, seg1);
            const __mmask16 k0 = _mm512_mask_cmp_ps_mask(seg0.first, s0, zero, _CMP_GT_OQ);
            const __mmask16 k1 = _mm512_mask_cmp_ps_mask(seg1.first, s1, zero, _CMP_GT_OQ);
            keep(q, k0, id0, s0);
            keep(q, k1, id1, s1);
        }
    }
}
}  // namespace detail

// Binned output (bins16), a sink taking whole 16-lane groups (add_lanes: the dense reduce's lists)
// or any token sink with add(token, doc, score) (run_sink: merge).
template <unsigned Bits,
          size_t Batch,
          bool Scaled = false,
          bool Factored = false,
          class Cache,
          class Tables,
          class Bins>
inline void scan_bucket_tile_signs(const Cache& cache,
                                   size_t cid,
                                   const std::pair<size_t, size_t>* visits,
                                   const Tables& tables,
                                   size_t dim,
                                   size_t n,
                                   Bins& out) {
    if (!n)
        return;
    size_t tokens[Batch];
    for (size_t q = 0; q < Batch; ++q)
        tokens[q] = visits[q].second;
    detail::sign_blocks<Bits, Batch, Scaled, Factored>(
        cache, cid, visits, tables, dim, n, [&](size_t q, __mmask16 k, __m512i id, __m512 s) {
            detail::add_kept(out, tokens[q], k, id, s);
        });
}

// Partitioned output (--regroup csr): one run per tile token in the arena's layout
// (scan_bucket_tile_partitioned), each document once with its bucket maximum.
template <unsigned Bits,
          size_t Batch,
          bool Scaled = false,
          bool Factored = false,
          class Cache,
          class Tables,
          class Arena>
inline void scan_bucket_tile_partitioned_signs(const Cache& cache,
                                               size_t cid,
                                               const std::pair<size_t, size_t>* visits,
                                               const Tables& tables,
                                               size_t dim,
                                               size_t n,
                                               Arena& out) {
    if (!n)
        return;
    size_t begin[Batch], cursor[Batch];
    const size_t base = out.reserve(Batch * n);
    for (size_t q = 0; q < Batch; ++q)
        begin[q] = cursor[q] = base + q * n;
    int* ids = out.ids.data();
    float* scores = out.scores.data();
    detail::sign_blocks<Bits, Batch, Scaled, Factored>(
        cache, cid, visits, tables, dim, n, [&](size_t q, __mmask16 k, __m512i id, __m512 s) {
            detail::store_kept(ids, scores, begin[q], cursor[q], k, id, s);
        });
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
