#pragma once
#include <immintrin.h>
#include <cstring>
#include "kernels/fastscan/fastscan_bits1_avx512.hpp"
#include "kernels/scan/bucket_tile_binned_avx512.hpp"
#include "kernels/scan/bucket_tile_partitioned_avx512.hpp"
#include "kernels/scan/bucket_tile_signs_avx512.hpp"

namespace mars::kernels {
// The one-bit scan query (ivf_settings::scan_query_bits 1). A token's score is matches - dim / 2,
// the sign agreement <sign(q), sign(x)> / 2, with no factor since the one-bit x one-bit estimate
// has none. It is an integer, kept when positive, so packed bins (bins16) store it as is
// (scale 1) and sums are exact. tables: each query token's bits1_tables, by token. Both kernels
// are scan_bucket_tile_signs<1> (bucket_tile_signs_avx512.hpp), shared with the 4-bit query.
template <size_t Batch, class Cache, class Bins, class Tables>
inline void scan_bucket_tile_bits1(const Cache& cache,
                                   size_t cid,
                                   const std::pair<size_t, size_t>* visits,
                                   const Tables& tables,
                                   size_t dim,
                                   size_t n,
                                   Bins& out) {
    scan_bucket_tile_signs<1, Batch>(cache, cid, visits, tables, dim, n, out);
}

// The same one-bit scan into the partitioned reduction's arena (--regroup csr), for the reductions
// that partition after scanning; the merge and dense reductions take the scores through run_sink.
// Every reduction thus receives the same kept segment maxima as bins16.
template <size_t Batch, class Cache, class Arena>
inline void scan_bucket_tile_partitioned_bits1(const Cache& cache,
                                               size_t cid,
                                               const std::pair<size_t, size_t>* visits,
                                               const std::vector<std::vector<uint8_t>>& tables,
                                               size_t dim,
                                               size_t n,
                                               Arena& out) {
    scan_bucket_tile_partitioned_signs<1, Batch>(cache, cid, visits, tables, dim, n, out);
}

// A bins-like sink for scan_bucket_tile_bits1: each kept (token, document, score) goes to that
// token's run, tokens[token].run.add(doc, score). `mask` marks the tokens touched in this bucket.
template <class Runs>
struct run_sink {
    using score_type = float;
    Runs& tokens;
    uint32_t& mask;

    void add(size_t token, int doc, float score) {
        tokens[token].run.add(doc, score);
        mask |= uint32_t(1) << token;
    }
};
}  // namespace mars::kernels
