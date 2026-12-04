#pragma once
// query_prep: rotates the query tokens like the index and builds their RaBitQ query objects for
// routing, the IVF scan and refinement. It also builds, once per query, what refinement and
// reranking need; the workers only read it. Refinement gets its tables (FastScan or AMX, per the
// flat store's backend and query bits). Reranking gets its query objects and integer layout (per
// the residual store's kernel).
#include <cstddef>
#include <vector>
#include "core/query.hpp"
#include "kernels/refine/refine_tables.hpp"
#include "kernels/rerank/query_layout.hpp"
#include "search/index.hpp"

namespace mars::exec {
class team;
}

namespace mars::search {
class flat_store;
class residual_store;
}  // namespace mars::search

namespace mars::search {
// One query's rotated tokens and the tables built from them.
struct query_tables {
    std::vector<float> rotated;          // nq x padded_dim
    std::vector<query_object> objects;   // routing, IVF scan, refinement
    kernels::refine_tables refine;       // refinement
    std::vector<query_object> residual;  // reranking (ex_bits = residual bits)
    kernels::residual_int::query_layout rerank_layout;
    bool has_rerank_layout = false;  // the residual kernel is an integer one
    // The tokens' Gram matrix q_i . q_k in float, nq x gram_lanes, where gram_lanes is nq rounded
    // up to 16 (padding 0). It gives V for the adaptive shortlist and for progressive reranking's
    // covariance bound.
    std::vector<float> gram;
    size_t gram_lanes = 0;

    const kernels::residual_int::query_layout* rerank() const {
        return has_rerank_layout ? &rerank_layout : nullptr;
    }
};

// What refinement and reranking work with for one query: the query's team, the index, the flat
// and residual stores and the query's prepared tables (prepare_refine_tables).
struct stage_context {
    const exec::team& team;
    const mvr_index& index;
    const flat_store& flat;
    const residual_store& residual;
    const query_tables& q;
    size_t nq;  // query tokens
};

// The query's non-zero token rows. Some encoders keep padding rows as zeros (XTR as WARP encodes
// it). Such a row adds exactly 0 to every document's score, so routing, refinement and reranking
// skip it; the bucket-owned scan keeps all rows, with no buckets for the skipped ones. Returns the
// rows to search, non-zero ones first, and sets `active` to their count (at least 1). `storage`
// holds a reordered copy only when a zero row precedes a non-zero one. With no zero rows
// (ColBERTv2) it returns `query` unchanged with active = nq.
const float* active_rows(
    const float* query, size_t nq, size_t dim, std::vector<float>& storage, size_t& active);
// Rotates `nq` query tokens (index.d floats each) and builds their query objects.
void prepare_query(const mvr_index& index, const float* query, size_t nq, query_tables& q);
// Builds the tables of refinement and reranking for the stores' configured kernels, after
// routing (a route-only query skips them).
void prepare_refine_tables(const mvr_index& index,
                           const search::flat_store& flat,
                           const search::residual_store& residual,
                           size_t nq,
                           query_tables& q);
}  // namespace mars::search
