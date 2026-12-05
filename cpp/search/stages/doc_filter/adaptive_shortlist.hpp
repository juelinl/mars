#pragma once
// The adaptive shortlist (--c-shortlist C, the confidence C_shortlist). Instead of a fixed
// K_rerank, each query reranks the candidates its refinement cannot rule out of the top k.
// With R a candidate's flat one-bit score, R_k the k-th best and z' = Phi^-1(C), the shortlist is
// every candidate with R >= R_k - z' x gamma x sqrt(V_k + mean V of the k best).
// The model: the reranking score's error given the one-bit score is Gaussian with variance
// gamma^2 x V, in R units (gamma: the paper's, Section 6.2). A document's V is the sum of G_ii' = q_i . q_i' over the query-token
// pairs whose one-bit winning document token coincides (the covariance form of progressive
// reranking's bound). V is needed only at the k-th document and as the mean over the k best.
// That mean is estimated from kMeanSamples = min(8, k) of the k best, one from the middle of each
// of that many equal rank blocks: V rises slightly with rank, so the top few would underestimate
// it, and computing the winners for every one of the k best would dominate the cut's time.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>
#include "kernels/rerank/query_layout.hpp"
#include "search/stages/query_prep/query_prep.hpp"

namespace mars::search {
// The adaptive shortlist's rule.
struct adaptive_rule {
    // C_shortlist in (0.5, 1). 0: off, the fixed shortlist applies and an adaptive_cut only
    // computes V.
    double confidence = 0;
    double gamma = 0.23;  // the error's standard deviation per unit sqrt(V), in one-bit score units
};

// One query's adaptive cut: the rule, the query's Gram matrix, and the query laid out for the
// winner kernel. variance() is const and may run on any worker.
class adaptive_cut {
public:
    adaptive_cut(const stage_context& context, const adaptive_rule& rule);

    const stage_context& context() const { return context_; }

    // No candidate more than this below the k-th one-bit score is reranked, since every
    // V <= (sum_i |q_i|)^2.
    double loosest() const { return loosest_; }

    // V of a document from its sign words (`count` tokens).
    double variance(const uint8_t* signs, size_t count) const;
    // Document j's sign words, for j < k a position among the k best; `words` is a caller-owned
    // buffer.
    using sign_source = std::function<const uint8_t*(size_t j, std::vector<uint64_t>& words)>;
    // The lowest one-bit score reranked, from the k best documents (best first) and the k-th's
    // score. It uses V of the k-th and the mean V of min(kMeanSamples, k) evenly spaced documents
    // among the k best (all of them when k <= kMeanSamples).
    static constexpr size_t kMeanSamples = 8;
    double threshold(const std::vector<size_t>& best, float kth, const sign_source& signs) const;

private:
    stage_context context_;
    double width_;    // z' x gamma
    double loosest_;  // width_ x sqrt(2) x sum_i |q_i|
    size_t lanes_;    // query tokens rounded up to 16
    bool vnni_;       // winners from the int8 query (kernels::one_bit_argmax_vnni)
    // vnni_: the int8 query, built unless the refinement's rows serve.
    kernels::residual_int::query_layout layout_;
    // vnni_: layout_ or the refinement's rows.
    const kernels::residual_int::query_layout* rows_ = nullptr;
    // Without vnni_: the float query as lanes_ / 16 x padded_dim x 16; query token 16 b + l's
    // coordinate d is at (b, d, l).
    std::vector<float> transposed_;
    const float*
        gram_;  // the query's Gram matrix (query_tables::gram): num_query_tokens x lanes_, padding 0
};
}  // namespace mars::search
