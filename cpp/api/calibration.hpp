#pragma once
// Fitting gamma, the adaptive shortlist's error scale (search::adaptive_cut), on an index's own
// queries. The tuner (api/tuner.hpp) runs the queries one at a time with query_settings::rerank_calibrate:
// every candidate is reranked exactly, and each query's trace keeps, for the first 2 x 300
// candidates by one-bit score, the one-bit score R, the exact 8-bit score S and the variance V of
// the one-bit estimate. The model: S = a R + (a per-query constant) + e, with e of standard deviation
// s0 sqrt(V); gamma = s0 / a puts that error in one-bit score units.
//
// A different gamma only renames the confidence C_shortlist: the shortlists the rule can produce
// are the same, so a tuned C_shortlist absorbs a wrong gamma. Fitting it keeps C_shortlist
// meaningful (C = 0.95 misses a true top-k document with probability about 5%) on a new embedding
// model or quantization.
#include <string>
#include <vector>
#include "trace/trace.hpp"

namespace mars::api {
struct gamma_fit {
    size_t queries = 0, fit_queries = 0,
           check_queries = 0;  // queries used; fitted on the first half
    // The model's slope a and error scale s0 (the exact score's error has standard deviation
    // s0 sqrt(V)); gamma = s0 / a.
    double slope = 0, error_scale = 0, gamma = 0;
    // The check on the second half: the standardized error e / (s0 sqrt(V)) should be standard
    // normal, and so should the rule's own quantity, the gap to the k-th, (e_d - e_ref) /
    // (s0 sqrt(V_d + V_ref)) for the documents below the k-th. Quantiles: |standardized| 95/99/99.9%
    // (normal 1.96/2.58/3.29), gap 95/99/99.9% (normal 1.64/2.33/3.09).
    double standardized_error_sd = 0, standardized_error_mean = 0, kth_gap_sd = 0, kth_gap_mean = 0;
    double standardized_error_quantiles[3] = {0, 0, 0}, kth_gap_quantiles[3] = {0, 0, 0};
};

// Fits gamma from the queries' traces, in query order (at least 20 queries).
gamma_fit fit_gamma(const std::vector<trace::rerank_calibration>& queries, size_t k);
// One line: the fit and its check.
std::string describe(const gamma_fit& fit);
}  // namespace mars::api
