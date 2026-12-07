#pragma once
// Reranking: each shortlisted document's score from its residuals (codes and scales) and the sign
// bits of its flat one-bit record; rerank.hpp then selects the top k. Progressive reranking
// (rerank_progressive, progressive_rerank) reads the high plane for the whole shortlist and the
// low plane only where the covariance bound cannot decide.
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "io/fetch.hpp"
#include "search/corpus_shape.hpp"
#include "search/stages/doc_filter/doc_filter.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/query_prep/query_prep.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "trace/trace.hpp"

namespace mars::exec {
class team;
}

namespace mars::search {
// How progressive reranking decides which documents read their low plane: the covariance bound
// and the rules built on it.
struct progressive_bounds {
    // The width, in standard deviations, of the intervals the early reads use: z' / sqrt(2), from
    // `confidence` (set by progressive_rerank).
    double z = 1;
    // Early reads, in the hybrid placement (the flat tier in DRAM, both planes read from SSD, where
    // SSD and CPU are both near their limits): low-plane reads are sent while the high plane is
    // still arriving (synchronous reads only; rerank_progressive). Once a worker has consumed half
    // of its high-plane records, it estimates the final thresholds from the bounds seen so far (an
    // increasing partial top-k: with a fraction f consumed, the r-th largest bound is estimated by
    // the ceil(r f)-th largest seen) and reads early every document that may reach the top m or
    // cross rank k by them. The final decision is unchanged: it reads whatever it needs that was not
    // read early, and drops early reads it does not need. In the all-SSD placement the drives are
    // the bottleneck, and early reads would only add bytes.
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
    // confidence (C_low, --c-low, in (0.5, 1)): the per-decision rule. Each
    // document is compared with the documents ranked k, k+1 and m by the estimate S, through the
    // standard deviation of the difference, sd = sqrt(sigma_d^2 + sigma_ref^2) (the two records'
    // dropped low-plane values are independent). It is out if S_ref(k) - S_d > z' sd, in if
    // S_d - S_ref(k+1) > z' sd, and a possible top-m document if S_ref(m) - S_d <= z' sd, where z'
    // is the one-sided normal quantile of `confidence` (at 0.95, a skipped document is on the
    // wrong side with probability below 5%). Every document that may cross rank k or reach the top
    // m reads its low plane (the 8-bit rerank's set); one below the k-th by the rule is out.
    double confidence = 0.99;
};

// Progressive reranking over the 8-bit residual's high and low planes (residual_plane_records).
// Every shortlisted document is scored from its high plane; one kernel pass gives its score S and
// the standard deviation sigma_d of its MaxSim error (the covariance bound, see
// progressive_bounds). Only documents that may reach the top k read their low plane, and their
// 8-bit records, rebuilt byte for byte, are scored by c.residual (the 8-bit scorer). With m < k, only the documents that may cross rank k or reach the top m read it: the
// top k is the 8-bit rerank's set, its first m in 8-bit order and ranks m+1..k ordered by the
// high-plane estimate. Documents that cannot reach the top k score -infinity. Each plane is in DRAM
// or read from SSD in its store's fetch mode (synchronous reads). With k and m the whole shortlist,
// every document reads its low plane: exact 8-bit scores (calibration). record.items: the shortlist; trace detail
// progressive_low_docs: the documents that read their low plane.
std::vector<float> rerank_progressive(const stage_context& context,
                                      const shortlist& best,
                                      const residual_store& high,
                                      const residual_store& low,
                                      progressive_bounds bounds,
                                      size_t k,
                                      size_t m,
                                      bool stream,
                                      trace::stage_record& record,
                                      trace::query_trace& trace);

// Space for the high-plane codes kept while the low plane is read: one per query in flight,
// reused across queries.
struct progressive_arena {
    std::unique_ptr<uint8_t[]> data;
    size_t bytes = 0;
};

// rerank_progressive step by step: read_high, read_low, scores. The shortlist, the stage
// context's referents and the arena must outlive the object. A query's reads may all go to one
// slot, as its high-plane reads are consumed before its low-plane reads are queued.
class progressive_rerank {
public:
    progressive_rerank(const stage_context& context,
                       const shortlist& best,
                       const residual_store& high,
                       const residual_store& low,
                       progressive_bounds bounds,
                       size_t k,
                       size_t m,
                       progressive_arena& arena);
    // Bounds every document from its high plane, with synchronous reads. t, when given, gets the
    // read and blocked times as trace details progressive_high_ms and progressive_high_blocked_ms.
    void read_high(bool stream, trace::stage_record& record, trace::query_trace* trace = nullptr);
    // Decides which documents need their low plane and reads and scores them (reads to `slot`).
    void read_low(bool stream,
                  trace::stage_record& record,
                  trace::query_trace& trace,
                  io::fetch_slot slot = io::fetch_slot::kResidual);
    // The shortlist's scores (-infinity: cannot reach the top k). Call once.
    std::vector<float> scores(bool stream,
                              trace::query_trace& trace,
                              io::fetch_slot slot = io::fetch_slot::kResidual);

private:
    void bound(size_t j, const uint8_t* rec, size_t worker);
    void begin_early();
    void early_arrival(size_t j, size_t worker, bool out);
    void early_consider(size_t j, size_t worker);
    void early_flush(size_t worker);
    void read_low_early(trace::stage_record& record,
                        trace::query_trace& trace,
                        io::fetch_slot slot);
    io::fetch_consumer keep_high();
    void score_high_resident();
    void decide(trace::query_trace& trace);
    void score_into(std::vector<float>& into, size_t j, const uint8_t* low_rec, size_t worker);
    void score_low_resident();
    std::vector<size_t> docs_of(const std::vector<size_t>& which) const;
    static void add(trace::stage_record& record, const io::fetch_timing& timing);
    stage_context context_;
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
    std::vector<size_t> need_;  // the documents that read their low plane
    bool early_on_ = false;
    io::fetch_trickle early_;
    std::vector<uint8_t> issued_;  // early: the document's low plane was sent
    // V per unit factor^2, num_query_tokens x cov_lanes_: the dropped bits' variance times (q_i . q_k).
    std::vector<float> cov_;
    size_t cov_lanes_ = 0;
    std::vector<float> sigma_;  // each document's sigma_d
    double z_decision_ = 0;     // confidence: z'
};

}  // namespace mars::search
