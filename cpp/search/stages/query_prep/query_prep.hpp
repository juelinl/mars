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
#include "search/corpus_shape.hpp"
#include "search/rotation.hpp"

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
    std::vector<float> rotated;          // num_query_tokens x padded_dim
    std::vector<query_object> objects;   // routing, IVF scan, refinement
    kernels::refine_tables refine;       // refinement
    std::vector<query_object> residual;  // reranking (ex_bits = residual bits)
    kernels::residual_int::query_layout rerank_layout;
    bool has_rerank_layout = false;  // the residual kernel is an integer one
    // The tokens' Gram matrix q_i . q_k in float, num_query_tokens x gram_lanes, where gram_lanes is num_query_tokens rounded
    // up to 16 (padding 0). It gives V for the adaptive shortlist and for progressive reranking's
    // covariance bound.
    std::vector<float> gram;
    size_t gram_lanes = 0;

    const kernels::residual_int::query_layout* rerank() const {
        return has_rerank_layout ? &rerank_layout : nullptr;
    }
};

// What refinement and reranking work with for one query: the query's team, the shape, the flat
// and residual stores and the query's prepared tables (prepare_refine_tables).
struct stage_context {
    const exec::team& team;
    const corpus_shape& shape;
    const flat_store& flat;
    const residual_store& residual;
    const query_tables& tables;
    size_t num_query_tokens;
};

// The query's non-zero token rows. Some encoders keep padding rows as zeros (XTR as WARP encodes
// it). Such a row adds exactly 0 to every document's score, so routing, refinement and reranking
// skip it; the leaf-owned scan keeps all rows, with no leaves for the skipped ones. Returns the
// rows to search, non-zero ones first, and sets `active` to their count (at least 1). `storage`
// holds a reordered copy only when a zero row precedes a non-zero one. With no zero rows
// (ColBERTv2) it returns `query` unchanged with active = num_query_tokens.
const float* active_rows(const float* query,
                         size_t num_query_tokens,
                         size_t dim,
                         std::vector<float>& storage,
                         size_t& active);
// Rotates `num_query_tokens` query tokens (rotation.dim() floats each) and builds their query objects with
// `ex_bits` extended bits (rotation_file::query_ex_bits).
void prepare_query(const rotation& rotation,
                   size_t ex_bits,
                   const float* query,
                   size_t num_query_tokens,
                   query_tables& q);
// Builds the tables of refinement and reranking for the stores' configured kernels, after
// routing (a route-only query skips them).
void prepare_refine_tables(const corpus_shape& shape,
                           const search::flat_store& flat,
                           const search::residual_store& residual,
                           size_t num_query_tokens,
                           query_tables& q);
}  // namespace mars::search
