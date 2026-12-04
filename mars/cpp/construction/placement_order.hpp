#pragma once
// The placed bundle's two orders, which put similar items next to each other on disk: chain_order
// walks the document kNN graph to order the documents, and ivf_leaf_chain orders the IVF clusters.
// Both reproduce a numpy reference implementation byte for byte, so numpy_compat ports numpy's
// random generator and float32 summation, and this file is compiled with -ffp-contract=off
// (CMakeLists.txt) so that the distances round as numpy's do.
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mars::construction {
namespace numpy_compat {
// np.add.reduce of n contiguous float32 values: pairwise summation with 8 accumulators per block of
// up to 128 values.
float pairwise_sum(const float* a, size_t n);

// numpy's PCG64 bit generator, seeded as np.random.default_rng(seed) seeds it (SeedSequence(seed)).
class pcg64 {
public:
    explicit pcg64(uint64_t seed);
    uint64_t next64();
    double next_double();  // Generator.random(): (next64 >> 11) * 2^-53

private:
    unsigned __int128 state_ = 0, inc_ = 0;
};

// np.argsort(np.random.default_rng(seed).random(n)). Equal values are ordered by index, which
// numpy's sort may not do, so `ties` counts adjacent equal values (none are expected).
std::vector<uint32_t> random_order(size_t n, uint64_t seed, size_t* ties = nullptr);
}  // namespace numpy_compat

// How chain_order reached each position, for the build log.
struct chain_stats {
    size_t docs = 0;
    size_t steps[5] = {};  // positions reached by: neighbour, backtrack, twohop, mean, random
    size_t restart_ties = 0;
    double graph_adjacent_fraction = 0;  // positions whose successor is a graph neighbour
    std::string json() const;
};

// The document order: a walk that moves from the last placed item to its most similar unvisited
// graph neighbour. When all of those are placed, the variant's fallbacks apply in turn: twohop
// tries the neighbours' neighbours, mean the item's mean-embedding candidates, dfs backtracks to
// the most recent item on the path with an unvisited neighbour. Otherwise the walk restarts at the
// next unvisited item of a seeded random order, argsort(default_rng(seed).random(n)).
//
// graph: n x graph_width ids, most similar first, of which the first k columns are used. cand:
// n x cand_width mean-embedding candidates, needed by the mean variants. variant: base, twohop,
// mean, twohop+mean, dfs or dfs+mean. first: the walk's first item (default: the random order's
// first). Returns file position -> item id.
std::vector<uint32_t> chain_order(const uint32_t* graph,
                                  size_t n,
                                  size_t graph_width,
                                  size_t k,
                                  const uint32_t* cand,
                                  size_t cand_width,
                                  const std::string& variant,
                                  uint64_t seed,
                                  chain_stats* stats = nullptr,
                                  int64_t first = -1);
// The IVF cluster order: parents in id order, and each parent's leaves in a greedy nearest-centroid
// chain by squared distance. mode chain grows the chain's tail from the parent's first leaf, which
// is chain_order's walk over the leaves' complete graph; mode both grows it at both ends. reps:
// leaves x dim float32 centroids. leaf_parent: each leaf's parent. Returns file position -> cluster
// id. The parents' chains run in parallel.
std::vector<uint32_t> ivf_leaf_chain(const float* reps,
                                     const uint32_t* leaf_parent,
                                     size_t leaves,
                                     size_t dim,
                                     const std::string& mode = "chain");
}  // namespace mars::construction
