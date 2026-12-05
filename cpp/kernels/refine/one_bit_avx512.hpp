#pragma once
// One-bit document scoring for refinement with AVX-512 FastScan tables. The kernels do no I/O,
// worker scheduling or top-k selection. The scalar reference is refine/one_bit_scalar.hpp.
#include <algorithm>
#include <limits>
#include <memory>
#include <vector>
#include "core/query.hpp"
#include "core/rabitq/fastscan.hpp"
#include "core/rabitq/lut.hpp"
#include "kernels/fastscan/fastscan_avx512.hpp"

namespace mars::kernels {
// MaxSim of one document, tokens doc_start .. doc_start + doc_length - 1 of the cache's 32-token
// FastScan blocks, with 16-bit (high-accuracy) tables. Batch query tokens share each pass over
// the document's blocks (Batch 1 unless q_doclen is a multiple of Batch). Per Batch query tokens:
//   1. per query token, its tables and, broadcast to 16 lanes, the table's dequantization
//      (ip = delta * sum + sum_vl, rabitq::Lut) and centering term cb1_sumq;
//   2. per block: the 32 tokens' integer table sums for every query (accumulate_hacc_queries),
//      each turned into score = (ip - cb1) * factor for tokens 0-15 and 16-31 (two registers)
//      and folded into the query's 32 running maxima under `mask`, the bits of the document's
//      tokens in the block (a block can hold other documents' tokens);
//   3. per query token, the maximum over its 32 lanes, added to the document's score in
//      query-token order.
template <size_t Batch, class Cache>
float score_documents_1bit(const Cache& cache,
                           size_t padded_dim,
                           const std::vector<std::unique_ptr<mars::rabitq::Lut<float>>>& luts,
                           const query_object* queries,
                           size_t q_doclen,
                           size_t doc_start,
                           size_t doc_length) {
    if constexpr (Batch != 1) {
        if (q_doclen % Batch)
            return score_documents_1bit<1>(
                cache, padded_dim, luts, queries, q_doclen, doc_start, doc_length);
    }
    {
        const size_t batch_begin = doc_start / 32, batch_end = (doc_start + doc_length - 1) / 32;
        const float* factors = cache.factors();
        float doc_score = 0;
        alignas(64) int32_t accum[Batch * 32];
        const __m512 neg_inf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        for (size_t first = 0; first < q_doclen; first += Batch) {
            const uint8_t* tables[Batch];
            __m512 maxima[Batch][2], delta[Batch], offset[Batch], bias[Batch];
            for (size_t q = 0; q < Batch; ++q) {
                const auto& lut = *luts[first + q];
                tables[q] = lut.lut();
                delta[q] = _mm512_set1_ps(lut.delta());
                offset[q] = _mm512_set1_ps(lut.sum_vl());
                bias[q] = _mm512_set1_ps(queries[first + q].cb1_sumq);
                maxima[q][0] = maxima[q][1] = neg_inf;
            }
            for (size_t batch = batch_begin; batch <= batch_end; ++batch) {
                // 2. accum[q * 32 + i]: token i of the block against query token first + q
                accumulate_hacc_queries<Batch>(cache.batch_codes(batch), tables, accum, padded_dim);
                size_t begin = std::max(doc_start, batch * 32) - batch * 32;
                size_t end = std::min(doc_start + doc_length, batch * 32 + 32) - batch * 32;
                uint32_t mask =
                    uint32_t((uint64_t(1) << end) - 1) & ~uint32_t((uint64_t(1) << begin) - 1);
                __m512 f0 = _mm512_loadu_ps(factors + batch * 32),
                       f1 = _mm512_loadu_ps(factors + batch * 32 + 16);
                for (size_t q = 0; q < Batch; ++q) {
                    __m512 ip0 =
                        _mm512_fmadd_ps(delta[q],
                                        _mm512_cvtepi32_ps(_mm512_loadu_si512(accum + q * 32)),
                                        offset[q]);
                    __m512 ip1 =
                        _mm512_fmadd_ps(delta[q],
                                        _mm512_cvtepi32_ps(_mm512_loadu_si512(accum + q * 32 + 16)),
                                        offset[q]);
                    __m512 v0 = _mm512_mul_ps(_mm512_sub_ps(ip0, bias[q]), f0);
                    __m512 v1 = _mm512_mul_ps(_mm512_sub_ps(ip1, bias[q]), f1);
                    // mask_max(src, m, a, b): max(a, b) where m is set, src elsewhere.
                    maxima[q][0] =
                        _mm512_mask_max_ps(maxima[q][0], __mmask16(mask), maxima[q][0], v0);
                    maxima[q][1] =
                        _mm512_mask_max_ps(maxima[q][1], __mmask16(mask >> 16), maxima[q][1], v1);
                }
            }
            // 3. Summed in query-token order, as the scalar reference.
            for (size_t q = 0; q < Batch; ++q)
                doc_score += _mm512_reduce_max_ps(_mm512_max_ps(maxima[q][0], maxima[q][1]));
        }
        return doc_score;
    }
}

// The same score from 8-bit tables (Lut built with use_hacc = false): one lookup per code nibble
// instead of two (fastscan::accumulate), uint16 sums (dim / 4 codebooks of at most 255 each:
// dim <= 1024). Coarser tables, so the scores differ from score_documents_1bit.
template <class Cache>
float score_documents_1bit8(const Cache& cache,
                            size_t padded_dim,
                            const std::vector<std::unique_ptr<mars::rabitq::Lut<float>>>& luts,
                            const query_object* queries,
                            size_t q_doclen,
                            size_t doc_start,
                            size_t doc_length) {
    const size_t batch_begin = doc_start / 32, batch_end = (doc_start + doc_length - 1) / 32;
    const float* factors = cache.factors();
    float doc_score = 0;
    alignas(64) uint16_t accum[32];
    const __m512 neg_inf = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    for (size_t q = 0; q < q_doclen; ++q) {
        const auto& lut = *luts[q];
        const __m512 delta = _mm512_set1_ps(lut.delta()), offset = _mm512_set1_ps(lut.sum_vl()),
                     bias = _mm512_set1_ps(queries[q].cb1_sumq);
        __m512 max0 = neg_inf, max1 = neg_inf;
        for (size_t batch = batch_begin; batch <= batch_end; ++batch) {
            mars::rabitq::fastscan::accumulate(
                cache.batch_codes(batch), lut.lut(), accum, padded_dim);
            const size_t begin = std::max(doc_start, batch * 32) - batch * 32;
            const size_t end = std::min(doc_start + doc_length, batch * 32 + 32) - batch * 32;
            const uint32_t mask =
                uint32_t((uint64_t(1) << end) - 1) & ~uint32_t((uint64_t(1) << begin) - 1);
            const __m512 f0 = _mm512_loadu_ps(factors + batch * 32),
                         f1 = _mm512_loadu_ps(factors + batch * 32 + 16);
            // The 32 uint16 sums in token order: the lower 256 bits (tokens 0-15) and the upper
            // (16-31), each widened to 16 int32, then scored and folded as score_documents_1bit.
            const __m512i sums = _mm512_load_si512(accum);
            const __m512 ip0 = _mm512_fmadd_ps(
                delta,
                _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(sums))),
                offset);
            const __m512 ip1 = _mm512_fmadd_ps(
                delta,
                _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(sums, 1))),
                offset);
            max0 = _mm512_mask_max_ps(
                max0, __mmask16(mask), max0, _mm512_mul_ps(_mm512_sub_ps(ip0, bias), f0));
            max1 = _mm512_mask_max_ps(
                max1, __mmask16(mask >> 16), max1, _mm512_mul_ps(_mm512_sub_ps(ip1, bias), f1));
        }
        doc_score += _mm512_reduce_max_ps(_mm512_max_ps(max0, max1));
    }
    return doc_score;
}

}  // namespace mars::kernels
