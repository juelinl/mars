#pragma once
// Reranking: each shortlisted document's score from its residuals (codes and scales) and the sign
// bits of its flat one-bit record; rerank.hpp then selects the top k. rerank_shortlist reads
// synchronously; submit_residual and finish_residual split it for the cross-query pipeline.
// Progressive reranking (rerank_progressive, progressive_rerank) reads the high plane for the
// whole shortlist and the low plane only where the covariance bound cannot decide.
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "io/fetch.hpp"
#include "search/index.hpp"
#include "search/stages/doc_filter/doc_filter.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/query_prep/query_prep.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "trace/trace.hpp"

namespace mars::exec {
class team;
}

namespace mars::search {
// mars_search --dump-shortlist / --dump-intervals: binary records for fitting and checking the two
// error models offline (the adaptive shortlist's and progressive reranking's), one block per
// query. An empty path leaves that dump off. Call once, before the first query.
void open_dumps(const std::string& shortlist, const std::string& intervals);
// Scores every shortlisted document from its residuals: from the DRAM copy, or read from SSD in
// the residual tier's fetch mode (`stream`: score records as they arrive). The sign bits come
// from the shortlist or its flat records. Read counts and times go to `record`.
std::vector<float> rerank_shortlist(const stage_context& c,
                                    const shortlist& best,
                                    bool stream,
                                    trace::stage_record& record);

// How progressive reranking decides which documents read their low plane: the covariance bound
// and the rules built on it.
struct progressive_bounds {
    // The interval rule's width in standard deviations (used when confidence is 0). With a
    // confidence, z becomes z' / sqrt(2) for the intervals of the early reads and the audit.
    double z = 1;
    // --progressive-audit: also score every shortlisted document at 8 bits into t.progressive. It
    // reads every low plane; the result is unchanged.
    bool audit = false;
    // 0: score the 4-bit planes. 4..7 (--progressive-split): emulate a high plane of that many bits
    // in DRAM from the 8-bit residual; the plane stores are unused. The high plane's score is the
    // 8-bit record's with its low 8 - split bits at their midpoint, and the low plane's read is
    // the DRAM record. Decisions, scores and low-plane counts are those of a real split; timings
    // and bytes are not. split 4 checks the emulation against the planes.
    size_t split = 0;
    // Which undecided documents read their low plane. all: every document that may cross rank k
    // or reach the top m (the 8-bit rerank's set). top_m: only those that may reach the top m
    // (ranks m+1..k by the high plane's estimate; the set may differ from the 8-bit rerank's).
    // none: no low-plane reads (every rank by the estimate). Documents whose upper bound is below
    // the k-th lower bound are out in every mode.
    enum class low_reads {
        all,
        top_m,
        none
    } reads = low_reads::all;
    // early (--progressive-early): send low-plane reads while the high plane is still arriving
    // (synchronous reads only; rerank_progressive). Once a worker has consumed half of its
    // high-plane records, it estimates the final thresholds from the bounds seen so far (an
    // increasing partial top-k: with a fraction f consumed, the r-th largest bound is estimated by
    // the ceil(r f)-th largest seen) and reads early every document that may reach the top m or
    // cross rank k by them. The final decision is unchanged: it reads whatever it needs that was
    // not read early, and drops early reads it does not need. automatic: on when the flat tier is
    // in DRAM and the high plane is read from SSD (the hybrid placement, where SSD and CPU are both
    // near their limits). In the all-SSD placement the drives are the bottleneck, and early reads
    // would only add bytes.
    enum class early_reads {
        automatic,
        on,
        off
    } early = early_reads::automatic;
    // The covariance bound. A document's interval is its high-plane score S -+ z sigma_d, where
    // sigma_d^2 is the variance of its MaxSim error when every dropped low-plane value is uniform
    // and independent. Two query tokens whose maxima fall on the same document token t share t's
    // low-plane values, so
    //   sigma_d^2 = 21.25 sum over query tokens i, i' with the same winning token t of
    //               f8_t^2 (q_i . q_i')
    // where 21.25 = (16^2 - 1) / 12 is a uniform 4-bit value's variance, and tokens that win on
    // different document tokens are independent. The score is the plain high-plane MaxSim, and the
    // winners come from the same kernel pass (kernels::residual_maxsim_argmax: blocked, VNNI,
    // AMX). z is a Gaussian quantile (1.15 covers 75% per document).
    // confidence (--c-low; 0: the interval rule at z): the per-decision rule. Each
    // document is compared with the documents ranked k, k+1 and m by the estimate S, through the
    // standard deviation of the difference, sd = sqrt(sigma_d^2 + sigma_ref^2) (the two records'
    // dropped low-plane values are independent). It is out if S_ref(k) - S_d > z' sd, in if
    // S_d - S_ref(k+1) > z' sd, and a possible top-m document if S_ref(m) - S_d <= z' sd, where z'
    // is the one-sided normal quantile of `confidence` (at 0.95, a skipped document is on the
    // wrong side with probability below 5%). z is then z' / sqrt(2) for the intervals of the early
    // reads and the audit, which gives the interval rule's decisions for equal widths.
    double confidence = 0;
};

// Progressive reranking over the 8-bit residual's high and low planes (residual_plane_images).
// Every shortlisted document is scored from its high plane; one kernel pass gives its score S and
// the standard deviation sigma_d of its MaxSim error (the covariance bound, see
// progressive_bounds). Only documents that may reach the top k read their low plane, and their
// 8-bit records, rebuilt byte for byte, are scored by c.residual's kernel as rerank_shortlist
// scores them. With m < k, only the documents that may cross rank k or reach the top m read it: the
// top k is the 8-bit rerank's set, its first m in 8-bit order and ranks m+1..k ordered by the
// high-plane estimate. Documents that cannot reach the top k score -infinity. Each plane is in DRAM
// or read from SSD in its store's fetch mode (synchronous reads here; progressive_rerank below
// splits the stage for the cross-query pipeline). record.items: the shortlist; trace detail
// progressive_low_docs: the documents that read their low plane.
std::vector<float> rerank_progressive(const stage_context& c,
                                      const shortlist& best,
                                      const residual_store& high,
                                      const residual_store& low,
                                      progressive_bounds bounds,
                                      size_t k,
                                      size_t m,
                                      bool stream,
                                      trace::stage_record& record,
                                      trace::query_trace& t);

// Space for the high-plane codes kept while the low plane is read: one per query in flight,
// reused across queries.
struct progressive_arena {
    std::unique_ptr<uint8_t[]> data;
    size_t bytes = 0;
};

// rerank_progressive step by step, so a pipelined query (search::disk_query) can suspend at each of
// its two reads:
//   submit_high | finish_high, submit_low | finish_low, scores
// rerank_progressive itself runs read_high, read_low, scores; a pipelined query may also use
// read_low for the low plane. A plane in DRAM is scored in the submitting call, which then returns
// false (nothing to wait for); so does submit_low when no document needs its low plane. The
// shortlist, the stage context's referents and the arena must outlive the object. A query's reads
// may all go to one slot, as its high-plane reads are consumed before its low-plane reads are
// queued.
class progressive_rerank {
public:
    progressive_rerank(const stage_context& c,
                       const shortlist& best,
                       const residual_store& high,
                       const residual_store& low,
                       progressive_bounds bounds,
                       size_t k,
                       size_t m,
                       progressive_arena& arena);
    // Bounds every document from its high plane, with synchronous reads. t, when given, gets the
    // read and blocked times as trace details progressive_high_ms and progressive_high_blocked_ms.
    void read_high(bool stream, trace::stage_record& record, trace::query_trace* t = nullptr);
    // The same in two steps: queue the high plane's reads in `job`, then consume them.
    bool submit_high(io::fetch_slot slot, io::fetch_job& job, trace::stage_record& record);
    void finish_high(io::fetch_job& job, trace::stage_record& record);
    // Decides which documents need their low plane and reads and scores them. The synchronous
    // low-plane (and audit) reads go to `slot`: in the pipeline the query's own, as other queries'
    // reads are in flight in the shared ones.
    void read_low(bool stream,
                  trace::stage_record& record,
                  trace::query_trace& t,
                  io::fetch_slot slot = io::fetch_slot::residual);
    // The same in two steps: decide and queue the low plane's reads in `job`, then consume them.
    bool submit_low(io::fetch_slot slot,
                    io::fetch_job& job,
                    trace::stage_record& record,
                    trace::query_trace& t);
    void finish_low(io::fetch_job& job, trace::stage_record& record);
    // The shortlist's scores (-infinity: cannot reach the top k); with bounds.audit also
    // t.progressive. Call once.
    std::vector<float> scores(bool stream,
                              trace::query_trace& t,
                              io::fetch_slot slot = io::fetch_slot::residual);

private:
    void bound(size_t j, const uint8_t* rec, size_t worker);
    void covdump_pairs(size_t j, const uint8_t* rec, size_t worker);  // --dump-intervals
    void begin_early();
    void early_arrival(size_t j, size_t worker, bool out);
    void early_consider(size_t j, size_t worker);
    void early_flush(size_t worker);
    void read_low_early(trace::stage_record& record, trace::query_trace& t, io::fetch_slot slot);
    io::fetch_consumer keep_high();
    void score_high_resident();
    void decide(trace::query_trace& t);
    void score_into(std::vector<float>& into, size_t j, const uint8_t* low_rec, size_t worker);
    void score_low_resident();
    std::vector<size_t> docs_of(const std::vector<size_t>& which) const;
    static void add(trace::stage_record& record, const io::fetch_timing& timing);
    stage_context c_;
    const shortlist& best_;
    const residual_store &high_, &low_;
    progressive_bounds bounds_;
    // n_: shortlisted documents; kk_ = min(k, n), mm_ = min(max(m, 1), kk_).
    size_t k_, m_, n_, kk_ = 0, mm_ = 0;
    progressive_arena& arena_;
    std::atomic<size_t> used_{0};  // arena bytes handed out
    // Per document: its score (-infinity: out), interval S -+ z sigma_d and estimate S.
    std::vector<float> exact_, lo_, hi_, mid_;
    // Per document: its kept high-plane codes in the arena (nullptr: not kept).
    std::vector<const uint8_t*> high_records_;
    // 1 where keep_high dropped the document's codes while streaming (its upper bound below k
    // lower bounds): out.
    std::vector<uint8_t> dropped_;
    // The high plane's query objects (low-plane values at their midpoint) and their prepared
    // layout.
    std::vector<query_object> point_;
    kernels::residual_int::query_layout layout_;
    const kernels::residual_int::query_layout* prepared_ = nullptr;
    // The decision's thresholds: the k-th largest lower bound, the (k+1)-th largest upper bound
    // and the m-th largest lower bound.
    float tau_k_ = 0, above_k_ = 0, tau_m_ = 0;
    std::vector<size_t> need_;       // the documents that read their low plane
    std::vector<uint8_t> decision_;  // audit: 0 out, 1 low plane, 2 kept estimate
    bool early_on_ = false;
    io::fetch_trickle early_;
    std::vector<uint8_t> issued_;  // early: the document's low plane was sent
    // V per unit factor^2, nq x cov_lanes_: the dropped bits' variance times (q_i . q_k).
    std::vector<float> cov_;
    size_t cov_lanes_ = 0;
    std::vector<float> sigma_;  // each document's sigma_d
    double z_decision_ = 0;     // confidence: z' (0: the interval rule)
    // --dump-intervals: per document, its pair statistics.
    std::vector<std::vector<float>> covdump_;

public:
    ~progressive_rerank();
};

// The plain reranking split for the cross-query pipeline: submit_residual queues the documents'
// residual reads in `job`; finish_residual consumes them and returns the scores, as
// rerank_shortlist would.
void submit_residual(const exec::team& team,
                     const search::residual_store& residual,
                     const std::vector<size_t>& docs,
                     io::fetch_slot slot,
                     io::fetch_job& job,
                     trace::stage_record& record);
std::vector<float> finish_residual(const stage_context& c,
                                   const shortlist& best,
                                   io::fetch_job& job,
                                   trace::stage_record& record);
}  // namespace mars::search
