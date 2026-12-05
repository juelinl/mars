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
// this placement and k), or the three knobs by hand.
struct search_settings {
    size_t k = 100;  // results per query
    // > 0: use the fastest tuned setting whose recall target is at least this (the index's
    // tuning.json). 0: use n_probe, k_doc and c_shortlist.
    double target_recall = 0;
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

// What an index holds and how it was opened.
struct index_info {
    std::string path, id;  // the index directory and the index's identity
    size_t dim = 0;        // embedding dimension
    size_t num_documents = 0, num_tokens = 0, num_leaves = 0;
    size_t query_tokens = 32;  // every query has exactly this many token embeddings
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

    // Searches num_queries queries, each query_tokens x dim floats, stored one after another.
    // One batch runs at a time: concurrent calls wait for each other.
    search_results search(const float* queries,
                          size_t num_queries,
                          const search_settings& settings = {}) const;

    const index_info& info() const;

private:
    struct impl;
    explicit index(std::unique_ptr<impl> state);
    std::unique_ptr<impl> impl_;
};

// The DRAM an open index holds, from its files' sizes (within 100 MiB of the measured resident
// set). Add the working memory: about 400 MiB plus about 40 MiB per query in flight (lane). While
// opening, an IVF placed in DRAM briefly takes about twice its size.
struct memory_estimate {
    uint64_t ivf = 0, flat = 0, residual = 0;  // each part's bytes, resident in DRAM
    uint64_t always = 0;                       // the router, document table and rotation

    // The bytes resident under a placement.
    uint64_t resident(const placement& where) const {
        return always + (where.ivf == location::kDram ? ivf : 0) +
               (where.flat == location::kDram ? flat : 0) +
               (where.residual == location::kDram ? residual : 0);
    }
};

MARS_API memory_estimate estimate_memory(const std::string& path);
}  // namespace mars
