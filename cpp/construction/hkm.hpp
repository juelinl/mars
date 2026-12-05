#pragma once
// Hierarchical k-means (HKM) for the IVF partitions. A coarse k-means over a token sample gives
// `parents` centroids, and each parent's sample members train its share of the `leaves`. Shares
// are proportional to occupancy and sum exactly to `leaves`. A token is assigned greedily to the
// nearest leaf among the leaves of its `probes` nearest parents. The leaves are the IVF partitions;
// the parents become the routers' coarse layer and group the leaves in the IVF order.
//
// Distances run on kernels/gemm/nearest (AMX-BF16 or exact fp32). With coarse_rescore = m > 0,
// every nearest-centroid decision takes the back end's top m as a shortlist and keeps the best by
// an fp32 rescoring (exact_score). The bf16 back ends then decide as fp32 does whenever the fp32
// best is in their top m. This covers each Lloyd iteration's assignment, the sample's parents, and
// the tokens' parents and leaves.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include "kernels/gemm/nearest.hpp"

namespace mars::construction {
using nearest_backend = kernels::nearest::backend;

// Rows handed to the nearest kernels: fp32, with a bf16 copy for the bf16 back ends. The fp32 rows
// are borrowed and must outlive the block.
class row_block {
public:
    // For the bf16 back ends the rows are converted to bf16, into `bf16_storage` (n x dim, owned by
    // the caller and reusable across blocks) or else into a private buffer.
    row_block(const float* rows,
              size_t n,
              size_t dim,
              nearest_backend kind,
              uint16_t* bf16_storage = nullptr);

    size_t size() const { return n_; }

    // The m nearest centroids of `c` for rows [first, first + count), on the calling thread.
    void top_m(const kernels::nearest::packed_centroids& c,
               size_t first,
               size_t count,
               size_t m,
               float* scores,
               uint32_t* ids) const;
    // The m nearest centroids for the listed rows, gathered into thread-local scratch.
    void top_m_rows(const kernels::nearest::packed_centroids& c,
                    const uint32_t* rows,
                    size_t count,
                    size_t m,
                    float* scores,
                    uint32_t* ids) const;

    const float* fp32() const { return rows_; }

private:
    const float* rows_;
    size_t n_, dim_;
    nearest_backend kind_;
    // Left uninitialized, so that the parallel conversion touches each page first.
    std::unique_ptr<uint16_t[]> owned_;
    uint16_t* bf16_ = nullptr;
};

struct kmeans_result {
    std::vector<float> centroids;  // k x dim
    std::vector<uint32_t> labels;  // n (final assignment)
    double objective = 0;          // mean squared distance, final assignment
    size_t empty_splits = 0;       // empty clusters refilled by splitting the largest one
};

// Lloyd's k-means from k distinct random rows. `parallel` runs assignment and accumulation on
// OpenMP threads; without it the call is single threaded, for use inside a parallel loop. rescore:
// as hkm_options::coarse_rescore.
kmeans_result kmeans(const float* x,
                     size_t n,
                     size_t dim,
                     size_t k,
                     size_t iters,
                     nearest_backend kind,
                     uint64_t seed,
                     bool parallel,
                     size_t rescore = 0);
// |c|^2 - 2 x.c in fp32 with 16-lane FMAs in a fixed order, the rescoring's score (the squared
// distance minus |x|^2). c_norm: |c|^2 as the packed centroids hold it.
float exact_score(const float* x, const float* c, float c_norm, size_t dim);

struct hkm_options {
    size_t parents = 4096, leaves = 1000000;
    size_t coarse_iters = 20, leaf_iters = 20;
    size_t coarse_points = 256;  // coarse k-means trains on parents x this many sample rows
    size_t probes = 8;           // parents searched per token by assign()
    nearest_backend kind = kernels::nearest::best_available();
    uint64_t seed = 1;
    // 0: the back end's own nearest centroid decides (bf16 on AMX). m > 0: its top m, at most 32
    // and at most the parent's leaves, rescored in fp32. mars_build defaults to 8.
    size_t coarse_rescore = 0;
};

// Seconds of train_hkm's steps: coarse k-means, the split into parents, the leaf k-means.
struct hkm_timing {
    double coarse_seconds = 0, split_seconds = 0, leaf_seconds = 0;
};

// A trained partition. Leaves are numbered parent by parent: the leaves of parent p are
// [first_leaf[p], first_leaf[p + 1]).
struct hkm_model {
    size_t dim = 0;
    std::vector<float> coarse;          // parents x dim
    std::vector<float> leaves;          // leaves x dim, grouped by parent
    std::vector<uint32_t> leaf_parent;  // leaves
    std::vector<size_t> first_leaf;     // parents + 1
    kernels::nearest::packed_centroids coarse_packed;
    std::vector<kernels::nearest::packed_centroids> leaf_packed;  // per parent
    double coarse_objective = 0, leaf_objective = 0;              // sample MSE
    size_t rescore = 0;  // hkm_options::coarse_rescore, which assign uses too

    size_t parents() const { return first_leaf.size() - 1; }

    size_t leaf_count() const { return leaf_parent.size(); }
};

// Trains the partition on n sample rows of dim floats (rotated); `timing` may be null.
hkm_model train_hkm(
    const float* sample, size_t n, size_t dim, const hkm_options& options, hkm_timing* timing);

// The training sample as train_hkm reads it when it is not in memory (mars_build spills
// it to the drives): n rows of dim floats, read in three ways. The model equals the one trained on
// the same rows in memory.
struct hkm_sample {
    using block_fn = std::function<void(size_t first, size_t count, const float* rows)>;
    size_t num_rows = 0;
    // The coarse k-means' rows: sample rows i * num_rows / sub for i < sub, in order, into dst.
    std::function<void(size_t sub, float* dst)> coarse_subset;
    // Every row in order, in blocks of a multiple of 512 rows (the last may be shorter):
    // f(first, count, rows).
    std::function<void(const block_fn& f)> scan;
    // Optional, called once every row's parent is known and before parent_rows. labels: n parents.
    // start: parents + 1 offsets of the rows grouped by parent, in sample order within a parent.
    std::function<void(const std::vector<uint32_t>& labels, const std::vector<size_t>& start)>
        parents_known;
    // The rows of `parent` (members: their sample indices, ascending) into dst. Called
    // concurrently for different parents.
    std::function<void(size_t parent, const uint32_t* members, size_t count, float* dst)>
        parent_rows;
};

hkm_model train_hkm(const hkm_sample& sample,
                    size_t dim,
                    const hkm_options& options,
                    hkm_timing* timing);

// Wall seconds of assign()'s phases, accumulated across calls.
struct assign_profile {
    double coarse_seconds = 0, group_seconds = 0, leaf_seconds = 0, select_seconds = 0;
};

// The nearest leaf of each row among the leaves of its `probes` nearest parents (1 to 32), on
// OpenMP threads. `score` receives |c|^2 - 2 x.c of the chosen leaf; add |x|^2 for the squared
// distance.
void assign(const hkm_model& model,
            const row_block& rows,
            size_t probes,
            uint32_t* leaf,
            float* score,
            assign_profile* profile = nullptr);
// The exhaustive nearest leaf over all leaves, for measuring the greedy error, on the model's back
// end or on `kind`.
void assign_exact(const hkm_model& model, const row_block& rows, uint32_t* leaf, float* score);
void assign_exact(const hkm_model& model,
                  const row_block& rows,
                  nearest_backend kind,
                  uint32_t* leaf,
                  float* score);
}  // namespace mars::construction
