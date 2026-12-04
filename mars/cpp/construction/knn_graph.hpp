#pragma once
// The document kNN graph behind the placement order (mars_build --onepass): each document's k most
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
struct knn_graph_options {
    size_t k = 16, iters = 12, hops = 4, rev = 8;
    double stop = 0.005;
    bool incremental = true;  // score only pairs reached through links that changed
    // The Chamfer kernel: auto (amx, else avx512, else lut, else portable), amx (AMX-INT8), avx512
    // (AVX-512 popcount), lut (AVX-512BW lookup tables, for CPUs without VPOPCNTDQ) or portable
    // (scalar popcount, any CPU). All give the same scores bit for bit.
    std::string kernel = "auto";
    // Score pairs without the per-token factors (chamfer_one_bit_*_nofactor: integer maxima of
    // D - 2 hamming). It is faster, and since the factors of normalized tokens are nearly constant,
    // the graph changes little. pair_scorer::exact keeps the factor-scaled Chamfer.
    bool constant_factor = false;
    // The start: NN-descent on the unit means (mean_nndescent.hpp, at least 32 neighbours per
    // mean), or an exact brute force over the means, which costs O(N^2).
    bool nndescent_start = true;
    // The NN-descent start scores mean pairs on int16 copies with AVX-512 VNNI where the CPU has it
    // (mean_nndescent_options::int16); false scores them in fp32. The onepass configuration sets it
    // with knn.mean_dot.
    bool mean_int16 = true;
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

// Builds the graph in memory from the encoder's output: `codes` (16 bytes per token, documents in
// order), `factors` (one per token) and `means` (docs x 128 unit means from add_unit_token and
// finish_unit_mean). The means are released once the start is built and before the 1-bit corpus is
// laid out, so the two never occupy memory together.
//
// The start takes each document's nearest documents by mean embedding: its first k begin the graph,
// and the max(31, k) nearest are kept as the chain order's mean candidates. Each iteration, every
// document scores its candidates with the 1-bit Chamfer kernel and keeps the k best of its
// neighbours and candidates, by score and then lower id. All documents update from the previous
// graph. Candidates are the first `hops` neighbours of each neighbour and up to `rev` reverse
// neighbours, a seeded random choice when there are more.
//
// Incremental mode follows NN-descent's new/old flags: a two-hop candidate counts only through a
// link that changed in the last iteration (a neighbour that entered the list, or a hop that entered
// the neighbour's first `hops`), and reverse neighbours only over links that entered. A pair
// reached only through old links was scored before, and the k-th best score never falls, so it
// would be rejected again.
knn_graph_result build_knn_graph(const std::vector<int>& doc_lens,
                                 const uint8_t* codes,
                                 const float* factors,
                                 std::vector<float> means,
                                 const knn_graph_options& options);
// Writes a rows x cols uint32 array as .npy (graph.npy, cand.npy) for mars_build --chain-order.
void save_npy_u32(const std::string& path, const uint32_t* values, size_t rows, size_t cols);

// A document's unit mean, the start's embedding: add each of its raw tokens in token order with
// add_unit_token, which adds the token normalized to unit length, then call finish_unit_mean. An
// all-zero token adds nothing.
inline void add_unit_token(const float* row, float* mean) {
    constexpr size_t dim = 128;
    float n2 = 0;
    for (size_t j = 0; j < dim; ++j)
        n2 += row[j] * row[j];
    if (n2 <= 0)
        return;
    const float inv = 1.f / std::sqrt(n2);
    for (size_t j = 0; j < dim; ++j)
        mean[j] += row[j] * inv;
}

inline void finish_unit_mean(float* mean) {
    constexpr size_t dim = 128;
    float n2 = 0;
    for (size_t j = 0; j < dim; ++j)
        n2 += mean[j] * mean[j];
    if (n2 > 0)
        for (size_t j = 0; j < dim; ++j)
            mean[j] /= std::sqrt(n2);
}
}  // namespace mars::construction
