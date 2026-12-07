#pragma once
// The document kNN graph behind the placement order (mars_build): each document's k most
// similar documents by the 1-bit Chamfer similarity, built with NN-descent on CPUs. The chain order
// (placement_order.hpp) walks this graph so that similar documents share pages on disk.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mars::construction {
// k: neighbours per document, 1 to 128. iters: the most iterations. hops: each neighbour's first
// `hops` neighbours are two-hop candidates. rev: reverse neighbours scored per document and
// iteration. stop: the iterations end once fewer than this fraction of the list entries change.
// The Chamfer kernel is the fastest the CPU has (AMX-INT8, else AVX-512 popcount, else AVX-512BW
// lookup tables, else scalar popcount; all give the same scores bit for bit).
struct knn_graph_options {
    size_t k = 16, iters = 12, hops = 4, rev = 8;
    double stop = 0.005;
    uint64_t seed = 1;
};

// graph: docs x k ids, best first (saved as graph.npy). cand: docs x cand_width mean-embedding
// candidates for the chain order (cand.npy). log: JSON with per-stage seconds and resident and peak
// memory, and per-iteration seconds, pairs scored, changed fraction and mean neighbour similarity.
struct knn_graph_result {
    std::vector<uint32_t> graph, cand;
    size_t docs = 0, k = 0, cand_width = 0;
    std::string log;
};

// Builds the graph in memory from the encoder's output: `codes` (code_bits / 8 bytes per token,
// 64 or 128 bits, documents in order), `factors` (one per token) and `means` (docs x dim unit means
// from add_unit_token and finish_unit_mean, dim <= code_bits). The means are released once the start is built and before the 1-bit corpus is
// laid out, so the two never occupy memory together.
//
// The start takes each document's nearest documents by mean embedding: its first k begin the graph,
// and the max(31, k) nearest are kept as the chain order's mean candidates. Each iteration, every
// document scores its candidates with the 1-bit Chamfer kernel and keeps the k best of its
// neighbours and candidates, by score and then lower id. All documents update from the previous
// graph. Candidates are the first `hops` neighbours of each neighbour and up to `rev` reverse
// neighbours, a seeded random choice when there are more.
//
// The iterations follow NN-descent's new/old flags: a two-hop candidate counts only through a
// link that changed in the last iteration (a neighbour that entered the list, or a hop that entered
// the neighbour's first `hops`), and reverse neighbours only over links that entered. A pair
// reached only through old links was scored before, and the k-th best score never falls, so it
// would be rejected again.
knn_graph_result build_knn_graph(const std::vector<int>& doc_lens,
                                 size_t dim,
                                 size_t code_bits,
                                 const uint8_t* codes,
                                 const float* factors,
                                 std::vector<float> means,
                                 const knn_graph_options& options);

// A document's unit mean of `dim` floats, the start's embedding: add each of its raw tokens in token
// order with add_unit_token, which adds the token normalized to unit length, then call
// finish_unit_mean. An all-zero token adds nothing.
inline void add_unit_token(const float* row, float* mean, size_t dim) {
    float n2 = 0;
    for (size_t j = 0; j < dim; ++j)
        n2 += row[j] * row[j];
    if (n2 <= 0)
        return;
    const float inv = 1.f / std::sqrt(n2);
    for (size_t j = 0; j < dim; ++j)
        mean[j] += row[j] * inv;
}

inline void finish_unit_mean(float* mean, size_t dim) {
    float n2 = 0;
    for (size_t j = 0; j < dim; ++j)
        n2 += mean[j] * mean[j];
    if (n2 > 0)
        for (size_t j = 0; j < dim; ++j)
            mean[j] /= std::sqrt(n2);
}
}  // namespace mars::construction
