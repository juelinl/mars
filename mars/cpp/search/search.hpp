#pragma once
// Runs one query through the six stages: query_prep, routing, ivf_scan, reduce, doc_filter
// and rerank (search.cpp lists what each does). search_query runs them in order;
// disk_query splits them at their reads for the cross-query pipeline.
#include <memory>
#include "core/search_params.hpp"
#include "io/fetch.hpp"
#include "search/ivf_tier.hpp"
#include "search/options.hpp"
#include "search/stages/ivf_scan/scan_profile.hpp"

namespace mars::trace {
struct query_trace;
}

namespace mars::search {
class residual_store;
class flat_store;
}  // namespace mars::search

namespace mars::search {
// The tiers a search reads and its stage settings, plus search::options (profiling).
struct disk_search_options : search::options {
    // The residual tier, for reranking.
    std::shared_ptr<search::residual_store> residual;
    // Progressive reranking (rerank_progressive): the 8-bit residual's high and low planes. When
    // set, reranking scores the shortlist from the high plane and reads the low plane only for
    // documents that may still reach the top k under the covariance bound (progressive_bounds).
    // In the cross-query pipeline each plane's reads are a pipeline step.
    std::shared_ptr<search::residual_store> residual_high, residual_low;
    // The interval rule's width in standard deviations (used when the query's C_low,
    // search_params::c_low, is 0).
    double progressive_z = 1;
    // The adaptive shortlist's gamma (adaptive_shortlist.hpp). Its confidence C_shortlist is
    // search_params::c_shortlist.
    double gamma = 0.23;
    // --rerank-calibrate: the shortlist is every candidate. The trace's calibration records R, S
    // and V of the first 2 x shortlist of them, around where a cut falls
    // (query_trace::calibration; search_query only).
    bool rerank_calibrate = false;
    // 4..7: emulate a high plane of that many bits in DRAM (progressive_bounds::split); 0: off.
    size_t progressive_split = 0;
    std::string progressive_reads = "all";   // all | top-m | none (progressive_bounds::reads)
    std::string progressive_early = "auto";  // auto | on | off (progressive_bounds::early)
    // Also score every shortlisted document at 8 bits (query_trace::progressive), for analysis.
    bool progressive_audit = false;
    size_t progressive_top_m = 0;  // the first m results come in exact 8-bit order; 0: all k
    // Cross-query pipeline: read the low plane inside the step that scores the high plane (one
    // pipeline step per query) instead of in a step of its own.
    bool progressive_low_inline = true;
    // Read the residuals for reranking as O_DIRECT extents in the residual tier's fetch mode
    // (score_batch_direct).
    bool direct_fetch = false;
    // The flat tier: one record of flat one-bit codes per document, for refinement. It is in DRAM
    // or read from SSD with io_uring. Reranking takes the residuals' signs from these records.
    std::shared_ptr<search::flat_store> flat;
    // Tracing: stop after routing, recording each token's buckets; record the candidates.
    bool route_only = false, trace_candidates = false;
    // Consume records as their reads complete. false (MARS_DISK_STREAM=0): every read of a stage
    // finishes first.
    bool stream = true;
    // The IVF scan's form and its query tokens per code tile (scan_choice).
    search::ivf_scan_variant scan_variant = search::ivf_scan_variant::grouped;
    size_t scan_group_batch = 0;
    // Page-mates (flat tier on SSD only): also refine the documents whose records lie wholly in
    // the pages that the candidates' reads cover. They compete with the candidates for the
    // shortlist, whose size is unchanged. Off: refine the candidates only.
    bool page_mates = false;
};

// Runs one query of nq tokens (nq x index.d floats) on the team's workers. Returns the top k
// document ids, best first, and fills the trace when one is given.
std::vector<size_t> search_query(const exec::team&,
                                 const mvr_index&,
                                 const ivf_tier&,
                                 const float*,
                                 size_t,
                                 size_t,
                                 const search_params&,
                                 const disk_search_options&,
                                 trace::query_trace* = nullptr);

// One query split at its SSD reads, for the cross-query pipeline (MARS_FETCH_BACKEND=cross).
// The reads are the IVF buckets, the flat records and the residual records; with progressive
// reranking the residual read is two reads, the high plane and then the low plane. The pipelined
// drivers keep up to four queries in flight on one team and run the newest stage first in each
// step:
//   route(q + 3) | scan(q + 2), submit_flat(q + 2) | finish_flat(q + 1), submit_residual(q + 1)
//   | finish_residual(q)
// so every read has about one step of other queries' compute to complete in. route queues the
// bucket reads when the IVF tier is read on the team; otherwise scan reads them. Because the reads
// of consecutive queries overlap, query `sequence` uses flat slot sequence mod 3 and IVF and
// residual slots sequence mod 2. With progressive reranking the residual slot is sequence mod 4,
// so at most four queries of a team may be in flight. Needs a flat tier and direct residual
// reads. The result equals search_query's for the same query.
class disk_query {
public:
    disk_query(const exec::team& team,
               const mvr_index& index,
               const ivf_tier& stage1,
               const float* query,
               size_t tokens,
               size_t k,
               const search_params& runtime,
               const disk_search_options& options,
               size_t sequence);
    ~disk_query();
    disk_query(const disk_query&) = delete;
    disk_query& operator=(const disk_query&) = delete;
    // The submitting calls return whether they queued reads. When they did not, the caller may
    // run the query's next stage at once.
    bool route();            // query_prep and routing; queue the bucket reads
    void scan();             // ivf_scan and reduce: the candidates
    bool submit_flat();      // queue the candidates' flat reads (none with the flat tier in DRAM)
    void finish_flat();      // refinement: score the candidates and select the shortlist
    bool submit_residual();  // queue the shortlist's residual reads (progressive: the high plane's)
    // Progressive reranking: bound the shortlist, then queue the low plane's reads, or read them
    // now when progressive_low_inline is set.
    bool submit_low();
    std::vector<size_t> finish_residual();       // reranking: score the shortlist; the top k
    const trace::query_trace& recorded() const;  // the trace so far

private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}  // namespace mars::search
