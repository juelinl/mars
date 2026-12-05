#pragma once
// Runs one query through the six stages: query_prep, routing, ivf_scan, reduce, doc_filter
// and rerank (search.cpp lists what each does). search_query runs them in order.
#include <vector>
#include "search/config.hpp"
#include "search/ivf_store.hpp"
#include "search/rotation.hpp"

namespace mars::exec {
class team;
}

namespace mars::trace {
struct query_trace;
}

namespace mars::search {
class residual_store;
class flat_store;
struct centroid_router;

// What a query runs over: the index's shape, rotation and router, the tiers and the load-time choices the stages read.
// A searcher builds it once and owns everything it refers to.
struct search_context {
    const corpus_shape& shape;
    const mars::rotation& rotation;
    size_t query_ex_bits;  // the query objects' extended bits (rotation_file::query_ex_bits)
    const centroid_router& router;
    const ivf_store& ivf;
    const flat_store& flat;
    // Reranking (rerank_progressive) over the 8-bit residual's high and low planes: the shortlist
    // is scored from the high plane, and the low plane is read only for documents that may still
    // reach the top k under the covariance bound (progressive_bounds). `residual` scores the 8-bit
    // records rebuilt from the two planes (a residual_store without a file).
    const residual_store& residual;
    const residual_store& residual_high;
    const residual_store& residual_low;
    size_t top_m = 0;  // the first m results come in exact 8-bit order; 0: all k
    // Consume records as their reads complete (disk_settings::stream). false: every read of a
    // stage finishes first.
    bool stream = true;
    bool profile = false;  // detailed timing in the trace
};

// The leaf-owned scan's query tokens per code tile.
inline constexpr size_t kScanGroupBatch = 4;

// Runs one query of num_query_tokens tokens (num_query_tokens x shape.dim floats) on the team's workers. Returns the top k
// document ids, best first, fills `scores` with their scores and the trace when given. With the flat tier on SSD,
// the documents whose records lie wholly in the pages that the candidates' reads cover
// (page-mates) are refined too; they compete with the candidates for the shortlist.
std::vector<size_t> search_query(const exec::team&,
                                 const search_context&,
                                 const float* query,
                                 size_t num_query_tokens,
                                 const query_settings&,
                                 trace::query_trace* = nullptr,
                                 std::vector<float>* scores = nullptr);
}  // namespace mars::search
