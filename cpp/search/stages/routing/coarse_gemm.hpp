#pragma once
// The fp32 coarse back end of the IVF routers (ivf_coarse): the scores of the query tokens against
// all coarse centroids as one blocked GEMM. A score is |c|^2 - 2 <q, c>, the squared L2 distance
// less |q|^2, which ranks a token's centroids the same way.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>
#include "exec/team.hpp"

namespace mars::search {
// The packed centroids, immutable after pack(). codes: [tile of 16 centroids][d][16], so one
// 16-lane load reads dimension k of a tile's centroids (lane = centroid). Padding centroids are
// zero and their scores are never stored. multiply() takes D = N = 0 for runtime shapes; common
// shapes instantiate compile-time loop bounds.
struct coarse_gemm {
    size_t dimension = 0, count = 0, padded = 0;
    std::vector<float> codes, norms;

    template <class Centroid>
    void pack(size_t d, size_t n, Centroid centroid) {
        if (!d || !n)
            throw std::invalid_argument("empty coarse matrix");
        dimension = d;
        count = n;
        padded = (n + 15) / 16 * 16;
        codes.assign(padded * d, 0);
        norms.assign(padded, 0);
        for (size_t j = 0; j < n; ++j) {
            const float* c = centroid(j);
            for (size_t k = 0; k < d; ++k) {
                codes[(j / 16 * d + k) * 16 + j % 16] = c[k];
                norms[j] += c[k] * c[k];
            }
        }
    }

    template <size_t B, size_t D = 0, size_t N = 0>
    void multiply(const exec::team& team,
                  const float* queries,
                  size_t num_queries,
                  float* scores) const {
        static_assert(B == 1 || B == 2 || B == 4 || B == 8);
        if (!queries || !scores || !num_queries || !count || (D && D != dimension) ||
            (N && N != count))
            throw std::invalid_argument("coarse GEMM shape");
        const size_t d = D ? D : dimension, n = N ? N : count, tiles = (n + 15) / 16;
        // Each (tile, query block) task owns disjoint output lanes, so there are no locks. Tasks
        // are tile-major in contiguous blocks: a worker keeps its slice of centroid tiles in L2
        // and reuses it for every query block, where a query-block-major order would stream the
        // whole matrix through each worker.
        const size_t qblocks = (num_queries + B - 1) / B;
        // A task: B queries (rows of q) x one tile of 16 centroids. Lane l of acc[b] accumulates
        // <q_b, c_l> over the d dimensions: per k, one load of the tile's dimension k, then q_b[k]
        // broadcast to all lanes and multiply-added. The scores |c|^2 - 2 <q, c>, i.e.
        // norm - (acc + acc), go to the tile's 16 columns of each query's row.
        team.for_blocks(qblocks * tiles, [&](size_t task, size_t) {
            const size_t tile = task / qblocks, qb = task % qblocks;
            const size_t valid = std::min(B, num_queries - qb * B);
#ifdef __AVX512F__
            const auto norm = _mm512_loadu_ps(norms.data() + tile * 16);
            // Lanes of real centroids: the masked stores leave the last tile's padding lanes
            // unwritten.
            const auto mask = __mmask16((1u << std::min(size_t(16), n - tile * 16)) - 1);
            if (valid == B) {
                // Full block: compile-time bounds keep the accumulators in registers, where a
                // runtime bound would spill them. The FMA order is the partial block's.
                __m512 acc[B];
                for (size_t b = 0; b < B; ++b)
                    acc[b] = _mm512_setzero_ps();
                const float* rows = queries + qb * B * d;
                for (size_t k = 0; k < d; ++k) {
                    const auto c = _mm512_loadu_ps(codes.data() + (tile * d + k) * 16);
                    for (size_t b = 0; b < B; ++b)
                        acc[b] = _mm512_fmadd_ps(_mm512_set1_ps(rows[b * d + k]), c, acc[b]);
                }
                for (size_t b = 0; b < B; ++b)
                    _mm512_mask_storeu_ps(scores + (qb * B + b) * n + tile * 16,
                                          mask,
                                          _mm512_sub_ps(norm, _mm512_add_ps(acc[b], acc[b])));
                return;
            }
            // Partial last query block: the same loop over the `valid` queries only.
            __m512 acc[B];
            for (size_t b = 0; b < B; ++b)
                acc[b] = _mm512_setzero_ps();
            for (size_t k = 0; k < d; ++k) {
                const auto c = _mm512_loadu_ps(codes.data() + (tile * d + k) * 16);
                for (size_t b = 0; b < valid; ++b)
                    acc[b] =
                        _mm512_fmadd_ps(_mm512_set1_ps(queries[(qb * B + b) * d + k]), c, acc[b]);
            }
            for (size_t b = 0; b < valid; ++b)
                _mm512_mask_storeu_ps(scores + (qb * B + b) * n + tile * 16,
                                      mask,
                                      _mm512_sub_ps(norm, _mm512_add_ps(acc[b], acc[b])));
#else
                for (size_t b = 0; b < valid; ++b)
                    for (size_t j = 0; j < std::min(size_t(16), n - tile * 16); ++j) {
                        float dot = 0;
                        for (size_t k = 0; k < d; ++k) dot += queries[(qb * B + b) * d + k] * codes[(tile * d + k) * 16 + j];
                        scores[(qb * B + b) * n + tile * 16 + j] = norms[tile * 16 + j] - 2 * dot;
                    }
#endif
        });
    }

    // Compile-time bounds for the common shape: 128 dimensions, 4096 centroids.
    template <size_t B>
    void dispatch(const exec::team& team,
                  const float* queries,
                  size_t num_queries,
                  float* scores) const {
        if (dimension == 128 && count == 4096)
            multiply<B, 128, 4096>(team, queries, num_queries, scores);
        else
            multiply<B>(team, queries, num_queries, scores);
    }

    // scores[t * count + c] for the num_queries query tokens (rows of q, `dimension` floats each), in query
    // blocks of 1, 2, 4 or 8 tokens.
    void search_scores(const exec::team& team,
                       const float* queries,
                       size_t num_queries,
                       float* scores) const {
        if (num_queries == 1)
            dispatch<1>(team, queries, num_queries, scores);
        else if (num_queries == 2)
            dispatch<2>(team, queries, num_queries, scores);
        else if (num_queries < 8)
            dispatch<4>(team, queries, num_queries, scores);
        else
            dispatch<8>(team, queries, num_queries, scores);
    }
};
}  // namespace mars::search
