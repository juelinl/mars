#pragma once
#include <algorithm>
#include <memory>
#include <utility>
#include <vector>
#include "core/query.hpp"
#include "core/rabitq/highacc_fastscan.hpp"
#include "core/rabitq/lut.hpp"
#include "kernels/fastscan/fastscan_avx512.hpp"

namespace mars::kernels {
// The per-entry IVF scan of one bucket, the reference for the partitioned kernels: scores tokens
// [lo, hi) of bucket cid for each of the Batch visiting query tokens with the high-accuracy
// FastScan tables and calls emit(doc, query_token, score) for every positive score, the one-bit
// estimate (delta * sum + sum_vl - cb1_sumq) * factor. The cache is borrowed and read only; the
// kernel does no I/O, scheduling or top-k selection.
template <size_t Batch, class Cache, class Emit>
inline void scan_bucket_tile(const Cache& cache,
                             size_t cid,
                             const std::pair<size_t, size_t>* visits,
                             const std::vector<std::unique_ptr<mars::rabitq::Lut<float>>>& luts,
                             const query_object* queries,
                             size_t dim,
                             size_t lo,
                             size_t hi,
                             Emit&& emit) {
    const int* docs = cache.packed_cluster_doc_ids(cid);
    const float* factors = cache.packed_cluster_factors(cid);
    const auto* codes = cache.packed_cluster_codes(cid);
    const uint8_t* tables[Batch];
    for (size_t q = 0; q < Batch; ++q)
        tables[q] = luts[visits[q].second]->lut();
    alignas(64) int32_t accum[Batch * 32];
    for (size_t b = lo / 32; b < (hi + 31) / 32; ++b) {
        const auto* ptr = codes + b * cache.code_bytes_per_vector() * 32;
        if constexpr (Batch == 1)
            mars::kernels::accumulate_hacc(ptr, tables[0], accum, dim);
        else
            accumulate_hacc_queries<Batch>(ptr, tables, accum, dim);
        for (size_t i = std::max(lo, b * 32); i < std::min(hi, b * 32 + 32); ++i) {
            for (size_t q = 0; q < Batch; ++q) {
                size_t token = visits[q].second;
                const auto& lut = *luts[token];
                float ip = lut.delta() * float(accum[q * 32 + i % 32]) + lut.sum_vl();
                float score = (ip - queries[token].cb1_sumq) * factors[i];
                if (score <= 0.0f)
                    continue;
                emit(docs[i], token, score);
            }
        }
    }
}
}  // namespace mars::kernels
