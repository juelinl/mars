#pragma once
// Document-level filtering (refinement): scores every candidate from its flat one-bit record,
// then selects the shortlist for reranking (the best `count` by one-bit score, or the adaptive
// shortlist). Reads are synchronous (refine_select).
#include <cstdint>
#include <vector>
#include "io/fetch.hpp"
#include "search/corpus_shape.hpp"
#include "search/stages/doc_filter/adaptive_shortlist.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/query_prep/query_prep.hpp"
#include "trace/trace.hpp"

namespace mars::exec {
class team;
}

namespace mars::search {
// Candidate i's one-bit score and flat record. Records stay valid until the next read into the
// same slot on the same team.
struct refined {
    std::vector<float> scores;
    std::vector<const uint8_t*> records;
};

// The shortlist, best first: its documents, their flat records or sign words (reranking takes the
// sign bits from them), and their one-bit scores.
struct shortlist {
    std::vector<size_t> docs;
    // Flat records, or empty when `signs` holds the sign words.
    std::vector<const uint8_t*> records;
    // refine_select from SSD: each document's sign words (flat_store::unpack_signs).
    std::vector<std::vector<uint64_t>> signs;
    std::vector<float> scores;  // each document's one-bit score
};

// The best `count` candidates by one-bit score, ties by candidate position; the trace gets their
// residual bytes and IDs. With `adaptive` and k, the shortlist is instead every candidate scoring
// at least the adaptive cut's threshold for the top k, at least k of them (the caller then passes
// all the candidates as `count`).
shortlist select(const corpus_shape& shape,
                 const std::vector<size_t>& candidates,
                 const refined& candidate,
                 size_t count,
                 size_t residual_bytes_per_token,
                 trace::query_trace& trace,
                 const adaptive_cut* adaptive = nullptr,
                 size_t k = 0);
// The adaptive cut's V (adaptive_cut::variance) of the shortlist's first `count` documents,
// computed in parallel.
std::vector<double> shortlist_variances(const adaptive_cut& cut, const shortlist& s, size_t count);
// refine_candidates then select, in one pass that keeps no flat records, so the reads reuse the
// fetch window. Each worker keeps the best `count` of the candidates it scores, without a lock,
// and the shortlist is the best `count` of their union: the same shortlist as select, best first.
// With the flat tier on SSD the shortlist carries `signs`, a copy of each kept document's sign
// words. In DRAM it carries `records`, pointers into the loaded file, and reranking unpacks the
// signs in parallel. With `adaptive`, as in select: each worker keeps the candidates within
// adaptive_cut::loosest of its own k-th best. A worker's k-th best is at most the final k-th, so
// no candidate the final threshold keeps is dropped.
shortlist refine_select(const stage_context& context,
                        const std::vector<size_t>& candidates,
                        size_t count,
                        bool stream,
                        size_t residual_bytes_per_token,
                        trace::query_trace& trace,
                        io::fetch_slot slot = io::fetch_slot::kFlat,
                        const adaptive_cut* adaptive = nullptr,
                        size_t k = 0);
}  // namespace mars::search
