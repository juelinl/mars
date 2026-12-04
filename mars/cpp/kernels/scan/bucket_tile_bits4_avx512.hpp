#pragma once
#include "kernels/fastscan/fastscan_bits4_avx512.hpp"
#include "kernels/scan/bucket_tile_signs_avx512.hpp"

namespace mars::kernels {
// The 4-bit scan query (ivf_settings::scan_query_bits 4, RaBitQ's query precision) on the
// one-bit codes. A token's score is (sum - 7 * dim) * score_scale * factor, where sum is
// sum_i s_i q_s[i] in the tables' unit (make_bits4_tables), kept when positive. These wrappers
// keep RaBitQ's per-token form: Scaled applies each token's score_scale, Factored the codes'
// factors (true by default). The scan's default, one step per query (make_bits4_query_tables),
// calls scan_bucket_tile_signs<4> with neither, as the one-bit query does.
template <size_t Batch, class Cache, class Bins, bool Factored = true>
inline void scan_bucket_tile_bits4(const Cache& cache,
                                   size_t cid,
                                   const std::pair<size_t, size_t>* visits,
                                   const std::vector<bits4_tables>& tables,
                                   size_t dim,
                                   size_t n,
                                   Bins& out) {
    scan_bucket_tile_signs<4, Batch, true, Factored>(cache, cid, visits, tables, dim, n, out);
}

// The same into the partitioned reduction's arena (--regroup csr).
template <size_t Batch, class Cache, class Arena, bool Factored = true>
inline void scan_bucket_tile_partitioned_bits4(const Cache& cache,
                                               size_t cid,
                                               const std::pair<size_t, size_t>* visits,
                                               const std::vector<bits4_tables>& tables,
                                               size_t dim,
                                               size_t n,
                                               Arena& out) {
    scan_bucket_tile_partitioned_signs<4, Batch, true, Factored>(
        cache, cid, visits, tables, dim, n, out);
}
}  // namespace mars::kernels
