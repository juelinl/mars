#pragma once
// Approximate k nearest neighbours of unit vectors by inner product, with NN-descent (Dong,
// Charikar and Li, WWW 2011). The placement kNN graph (knn_graph.cpp) uses it on the document means
// only to seed its Chamfer NN-descent. An exact brute force over the means costs O(N^2), NN-descent
// O(N k^2) per iteration, and an approximate seed suffices since the Chamfer iterations refine it.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mars::construction {
// k: neighbours kept per node. sample: new and old neighbours sampled per node and iteration.
// The search stops after `iters` iterations or once fewer than stop x n x k list entries change.
struct mean_nndescent_options {
    size_t k = 32, sample = 16, iters = 20;
    double stop = 0.001;
    uint64_t seed = 1;
    // Score pairs on int16 copies of the vectors with AVX-512 VNNI (mean_dot_vnni.cpp) instead of
    // fp32 dot products. Every coordinate is multiplied by one common scale, 0.98 times the smaller
    // of 32767 / max |x_j| and 32768 / max |x|, and rounded. The first bound keeps coordinates in
    // int16, the second keeps every int32 dot product from overflowing (Cauchy-Schwarz). Falls back
    // to fp32 without VNNI or when dim is not a multiple of 32.
    bool int16 = true;
};

struct mean_nndescent_stats {
    size_t iterations = 0;
    bool int16 = false;  // the pairs were scored in int16 (VNNI)
    // Per iteration: wall seconds, the fraction of list entries that changed, the pairs scored.
    std::vector<double> seconds, changed;
    std::vector<size_t> pairs;
};

// Each node keeps its k best neighbours, each with a similarity, an id and a new/old flag. In one
// iteration every node samples up to `sample` new neighbours (which then turn old) and `sample` old
// ones, and the reverses of those samples are collected, up to `sample` each. Every node then joins
// its sampled lists locally: each (new, new) and (new, old) pair is scored once and offered to both
// nodes' lists. The start is random (seeded), and per-node spin locks guard the lists.
//
// vectors: n x dim unit-length floats, so the inner product is the cosine. Writes `out`: n x width
// ids (width <= k), each row the node's nearest other nodes best first. A row with fewer than width
// neighbours found repeats its last id.
mean_nndescent_stats mean_nndescent(const float* vectors,
                                    size_t n,
                                    size_t dim,
                                    size_t width,
                                    uint32_t* out,
                                    const mean_nndescent_options& options);
// The VNNI int16 inner product behind options.int16 (dim a multiple of 32) and its CPU check.
bool mean_dot_vnni_available();
int32_t mean_dot_vnni(const int16_t* a, const int16_t* b, size_t dim);
}  // namespace mars::construction
