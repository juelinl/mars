// query_prep (query_prep.hpp): zero-row detection, rotation, and the per-query tables of
// refinement and reranking.
#include "search/stages/query_prep/query_prep.hpp"
#include <immintrin.h>
#include <algorithm>
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/residual_store.hpp"

namespace mars::search {
const float* active_rows(const float* query,
                         size_t num_query_tokens,
                         size_t dim,
                         std::vector<float>& storage,
                         size_t& active) {
    auto zero = [&](size_t i) {
        return std::all_of(query + i * dim, query + (i + 1) * dim, [](float v) { return v == 0; });
    };
    std::vector<size_t> rows, zeros;
    for (size_t i = 0; i < num_query_tokens; ++i)
        (zero(i) ? zeros : rows).push_back(i);
    active = std::max<size_t>(1, rows.size());
    if (zeros.empty() || rows.empty() || rows.back() < zeros.front())
        return query;  // already non-zero first
    storage.resize(num_query_tokens * dim);
    size_t at = 0;
    for (auto list : {&rows, &zeros})
        for (size_t i : *list)
            std::copy(query + i * dim, query + (i + 1) * dim, storage.data() + dim * at++);
    return storage.data();
}

void prepare_query(const rotation& rotation,
                   size_t ex_bits,
                   const float* query,
                   size_t num_query_tokens,
                   query_tables& q) {
    const size_t dim = rotation.dim(), padded_dim = rotation.padded_dim();
    q.rotated.resize(num_query_tokens * padded_dim);
    for (size_t i = 0; i < num_query_tokens; ++i)
        rotation.rotate(&query[i * dim], &q.rotated[i * padded_dim]);
    q.objects.resize(num_query_tokens);
    for (size_t i = 0; i < num_query_tokens; ++i)
        q.objects[i] = query_object(&q.rotated[i * padded_dim], padded_dim, ex_bits);
}

void prepare_refine_tables(const corpus_shape& shape,
                           const search::flat_store& flat,
                           const search::residual_store& residual,
                           size_t num_query_tokens,
                           query_tables& q) {
    flat.prepare_refine(q.objects.data(), num_query_tokens, q.refine);
    q.residual.clear();
    for (size_t t = 0; t < num_query_tokens; ++t)
        q.residual.emplace_back(
            q.rotated.data() + t * shape.padded_dim, shape.padded_dim, residual.residual_bits());
    q.has_rerank_layout =
        residual.prepare_rerank(q.residual.data(), num_query_tokens, q.rerank_layout);
    const size_t dim = shape.padded_dim;
    // The Gram matrix is symmetric: compute the lower triangle and mirror it.
    q.gram_lanes = (num_query_tokens + 15) / 16 * 16;
    q.gram.assign(num_query_tokens * q.gram_lanes, 0.f);
    for (size_t i = 0; i < num_query_tokens; ++i) {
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
