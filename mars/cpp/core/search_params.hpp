#pragma once

namespace mars {
// Per-query search settings (one plan row): the paper's n_probe, K_doc, C_shortlist and C_low.
struct search_params {
    int nprobe = 128;     // n_probe: IVF buckets probed per query token
    int k_doc = 0;        // K_doc: documents the reduction keeps for refinement; must be set
    int shortlist = 300;  // fixed shortlist: documents reranked from the residual tier
    // C_shortlist in (0.5, 1): each query reranks the candidates whose one-bit scores cannot rule
    // them out of the top k at this confidence (search::adaptive_cut). 0 uses `shortlist`.
    double c_shortlist = 0;
    // C_low, progressive reranking's per-decision confidence (progressive_bounds::confidence): a
    // document skips its low plane only when that skip is right with probability >= C_low. 0: the
    // covariance bound's interval rule at the options' progressive_z.
    double c_low = 0.99;
};
}  // namespace mars
