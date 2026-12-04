// query_prep (query_prep.hpp): zero-row detection, rotation, and the per-query tables of
// refinement and reranking.
#include "search/stages/query_prep/query_prep.hpp"
#include <immintrin.h>
#include <algorithm>
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/residual_store.hpp"

namespace mars::search {
const float* active_rows(
    const float* query, size_t nq, size_t dim, std::vector<float>& storage, size_t& active) {
    auto zero = [&](size_t i) {
        return std::all_of(query + i * dim, query + (i + 1) * dim, [](float v) { return v == 0; });
    };
    std::vector<size_t> rows, zeros;
    for (size_t i = 0; i < nq; ++i)
        (zero(i) ? zeros : rows).push_back(i);
    active = std::max<size_t>(1, rows.size());
    if (zeros.empty() || rows.empty() || rows.back() < zeros.front())
        return query;  // already non-zero first
    storage.resize(nq * dim);
    size_t at = 0;
    for (auto list : {&rows, &zeros})
        for (size_t i : *list)
            std::copy(query + i * dim, query + (i + 1) * dim, storage.data() + dim * at++);
    return storage.data();
}

void prepare_query(const mvr_index& index, const float* query, size_t nq, query_tables& q) {
    q.rotated.resize(nq * index.padded_dim);
    for (size_t i = 0; i < nq; ++i)
        index.rotator->rotate(&query[i * index.d], &q.rotated[i * index.padded_dim]);
    q.objects.resize(nq);
    for (size_t i = 0; i < nq; ++i)
        q.objects[i] =
            query_object(&q.rotated[i * index.padded_dim], index.padded_dim, index.ex_bits);
}

void prepare_refine_tables(const mvr_index& index,
                           const search::flat_store& flat,
                           const search::residual_store& residual,
                           size_t nq,
                           query_tables& q) {
    flat.prepare_refine(q.objects.data(), nq, q.refine);
    q.residual.clear();
    for (size_t t = 0; t < nq; ++t)
        q.residual.emplace_back(
            q.rotated.data() + t * index.padded_dim, index.padded_dim, residual.residual_bits());
    q.has_rerank_layout = residual.prepare_rerank(q.residual.data(), nq, q.rerank_layout);
    const size_t dim = index.padded_dim;
    // The Gram matrix is symmetric: compute the lower triangle and mirror it.
    q.gram_lanes = (nq + 15) / 16 * 16;
    q.gram.assign(nq * q.gram_lanes, 0.f);
    for (size_t i = 0; i < nq; ++i) {
        const float* a = q.residual[i].rotated_query;
        for (size_t j = 0; j <= i; ++j) {
            const float* b = q.residual[j].rotated_query;
            float g;
            // 16 products per FMA, lane l summing the dimensions d = l mod 16; then the lanes are
            // added.
            if (dim % 16 == 0) {
                __m512 acc = _mm512_setzero_ps();
                for (size_t d = 0; d < dim; d += 16)
                    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + d), _mm512_loadu_ps(b + d), acc);
                g = _mm512_reduce_add_ps(acc);
            } else {
                g = 0;
                for (size_t d = 0; d < dim; ++d)
                    g += a[d] * b[d];
            }
            q.gram[i * q.gram_lanes + j] = q.gram[j * q.gram_lanes + i] = g;
        }
    }
}
}  // namespace mars::search
