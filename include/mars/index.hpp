#pragma once
// Opening an index and searching it.
//
//     mars::index index = mars::index::open("index_dir");      // the hybrid placement
//     mars::search_results results = index.search(queries, num_queries, {.target_recall = 0.95});
//     // results.ids[q * results.k + i]: query q's i-th best document
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include "mars/version.hpp"

namespace mars {
// Where a part of the index lives while it is searched.
enum class location {
    kDram,
    kSsd
};

// Where each of the three parts lives: the IVF (token-level filtering), the flat one-bit codes
// (document-level filtering) and the residuals (reranking).
struct placement {
    location ivf = location::kDram, flat = location::kDram, residual = location::kSsd;

    // Everything in DRAM: the highest throughput, the most memory.
    static constexpr placement all_dram() {
        return {location::kDram, location::kDram, location::kDram};
    }

    // The filtering parts in DRAM, the residuals on SSD (the default): a quarter to a third of the
    // memory of all DRAM, at 73 to 87% of its throughput on the paper's corpora.
    static constexpr placement hybrid() {
        return {location::kDram, location::kDram, location::kSsd};
    }

    // Everything on SSD: the least memory.
    static constexpr placement all_ssd() {
        return {location::kSsd, location::kSsd, location::kSsd};
    }

    // "ram,ram,ssd" and so on: each part's location, in the order ivf, flat, residual.
    MARS_API std::string str() const;
    // Parses str()'s form.
    MARS_API static placement parse(const std::string& text);

    friend bool operator==(const placement&, const placement&) = default;
};

struct open_options {
    struct placement placement = placement::hybrid();
    size_t threads = 0;  // worker threads; 0: every CPU this process may use
    // Queries a batch search runs at once, each on threads / lanes threads. Many one-thread lanes
    // give the highest throughput; one lane with every thread gives the lowest latency per query.
    size_t lanes = 1;
    // The SSD read settings: "auto" (detects an AWS i7i instance, else generic), "i7i", "generic"
    // or the path of a device profile file.
    std::string device = "auto";
};

// How one search trades speed for recall. Give a recall target (the setting mars_tune found for
// this placement, k and query length), or the three knobs by hand.
struct search_settings {
    size_t k = 100;  // results per query
    // Token embeddings per query: 16, 32 (ColBERTv2 and most late-interaction encoders) or 64.
    // An encoder that leaves padding rows as zeros needs no other length: zero rows add nothing to
    // any score and are skipped.
    size_t query_tokens = 32;
    // > 0: use the fastest tuned setting whose recall target is at least this (the index's
    // tuning.json). 0: use n_probe, k_doc and c_shortlist.
    double target_recall = 0;
    // n_probe and k_doc beyond the index's size mean all of it (every leaf, every document).
    size_t n_probe = 96;         // IVF leaves probed per query token
    size_t k_doc = 1800;         // candidates kept after token-level filtering
    double c_shortlist = 0.975;  // shortlist confidence, in (0.5, 1)
};

struct search_results {
    size_t num_queries = 0, k = 0;
    // num_queries x k, best first. Query q's results are ids[q * k ... q * k + k - 1]; a query with
    // fewer than k results pads with id -1 and score -infinity.
    std::vector<int64_t> ids;
    std::vector<float> scores;  // the MaxSim scores the results are ranked by
    double wall_ms = 0;         // the batch's wall time
};

// How index::tune searches for the fastest settings.
struct tune_options {
    size_t k = 100;            // Recall@k and results per query
    size_t query_tokens = 32;  // token embeddings per query: 16, 32 or 64
    // The recall targets to find settings for.
    std::vector<double> targets = {0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99};
    // A setting qualifies for target T when its recall on the training queries is at least
    // T + min(margin, (1 - T) / 10).
    double margin = 0.005;
    // Two close finalists are measured this many more times, interleaved; the median decides.
    size_t repeats = 3;
    // The shortlist's error scale: 0 uses the index's fitted gamma, or fits it when there is none
    // (on up to 500 of the training queries); > 0 uses this value.
    double gamma = 0;
    bool refit_gamma = false;  // fit gamma even when the index has one
    bool write = true;         // store the settings in the index's tuning.json
};

// The fastest setting found for one recall target.
struct tuned_setting {
    double target = 0, required = 0;  // required: the training recall the target asked for
    bool reachable = false;
    size_t n_probe = 0, k_doc = 0;
    double c_shortlist = 0;
    double recall = 0, qps = 0;  // measured on the training queries
};

struct tuning_result {
    double gamma = 0;  // the gamma the settings were tuned with
    bool gamma_fitted = false;
    std::vector<tuned_setting> settings;  // one per target, in order
};

// What an index holds and how it was opened.
struct index_info {
    std::string path, id;  // the index directory and the index's identity
    size_t dim = 0;        // embedding dimension
    size_t num_documents = 0, num_tokens = 0, num_leaves = 0;
    struct placement placement;
    size_t threads = 0, lanes = 0;
    std::string kernels;  // the compute kernels chosen for this CPU
    double load_ms = 0;
};

class MARS_API index {
public:
    // Opens the index in directory `path`, loading the parts placed in DRAM.
    static index open(const std::string& path, const open_options& options = {});

    ~index();
    index(index&&) noexcept;
    index& operator=(index&&) noexcept;

    // Searches num_queries queries, each settings.query_tokens x dim floats, stored one after
    // another.
    // One batch runs at a time: concurrent calls wait for each other.
    search_results search(const float* queries,
                          size_t num_queries,
                          const search_settings& settings = {}) const;

    // Finds the fastest setting for each recall target in this placement and at this thread and
    // lane count, on training queries: num_queries queries (each options.query_tokens x dim
    // floats) and their exact top documents, ground_truth[q * ground_truth_k + i] best first,
    // ground_truth_k >= k. Afterwards search() takes these targets for that query length. Takes minutes: it runs many passes over the
    // queries. Use a few hundred to a few thousand queries drawn at random from those you serve.
    tuning_result tune(const float* queries,
                       size_t num_queries,
                       const int64_t* ground_truth,
                       size_t ground_truth_k,
                       const tune_options& options = {});

    const index_info& info() const;

private:
    struct impl;
    explicit index(std::unique_ptr<impl> state);
    std::unique_ptr<impl> impl_;
};
}  // namespace mars
