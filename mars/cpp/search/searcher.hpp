#pragma once
// The serving engine: loads a bundle and answers queries through search::search_query. It owns
// the index, the router and the IVF, flat and residual tiers, each in DRAM or on SSD as
// configured. search() is const and may run concurrently from several query lanes. Drivers,
// settings parsing and output live in the apps.
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "config/settings.hpp"
#include "kernels/plan.hpp"
#include "search/search.hpp"

namespace mars::storage {
class bundle;
class persisted_ivf;
class ivf_lookup;
}  // namespace mars::storage

namespace mars::search {
// A bundle's files (resolve_bundle).
struct serving_inputs {
    std::string index;              // rotation.bin
    std::string doclens;            // documents.bin
    std::string raw;                // residual tier (4 or 8 bits)
    std::string ivf, flat, router;  // persisted IVF, flat tier, RaBitQ router (optional)
    std::string router_leaves;  // the int8 IVF router (optional; the default router when present)
    std::string ivf_lookup;     // IVF lookup index (optional; for flat_backend "ivf")
    // The 8-bit residual's high and low planes (optional; for progressive reranking).
    std::string residual_high, residual_low;
};

// A bundle's files for the chosen residual precision (4 or 8 bits).
struct resolved_bundle {
    std::unique_ptr<storage::bundle> bundle;
    serving_inputs inputs;
    std::string residual_tier;  // residual4 | residual8
};

// Finds a bundle's files for `residual_bits` (4 or 8). `layouts` overrides the served layout of
// a tier.
resolved_bundle resolve_bundle(const std::string& dir,
                               unsigned residual_bits,
                               const std::map<std::string, std::string>& layouts = {});

// Loading and serving choices (the MARS_* settings that shape a searcher).
struct serving_config {
    std::string ivf_backend = "resident";   // resident | partition
    std::string residual_backend = "disk";  // disk | resident
    // Progressive reranking over the 8-bit residual's high and low planes (rerank_progressive):
    // off | on | auto. auto is on when the bundle has the planes (and no emulated split), else off.
    // The low plane lives where residual_backend says, the high plane where
    // residual_high_backend says (empty: the same place).
    std::string rerank_progressive = "auto";
    double progressive_z = 0.5;  // the interval rule's width (when the query's c_low is 0)
    // The adaptive shortlist's error standard deviation per unit of sqrt(V), in one-bit score
    // units.
    double gamma = 0.23;
    // Rerank every candidate and trace R, S and V (query_trace::calibration).
    bool rerank_calibrate = false;
    // 4..7: emulate a high plane of that many bits in DRAM (progressive_bounds::split); 0: off.
    size_t progressive_split = 0;
    std::string progressive_reads = "all";   // all | top-m | none (progressive_bounds::reads)
    std::string progressive_early = "auto";  // auto | on | off (progressive_bounds::early)
    // The high plane's query precision: 8 (an int8 query, kernel amx8, AMX only) or 16. 0: auto,
    // which is 8 with the AMX rerank in the hybrid placement and 16 otherwise.
    size_t progressive_high_query_bits = 0;
    // Also score every shortlisted document at 8 bits (query_trace::progressive).
    bool progressive_audit = false;
    size_t progressive_top_m = 10;      // the first m results in exact 8-bit order (0: all k)
    std::string residual_high_backend;  // disk | resident; empty: residual_backend
    std::string flat_backend = "disk";  // disk | resident | ivf (gathered from the resident IVF)
    // Coarse buckets per token: auto = clamp(nprobe, 32, 256), or a count.
    std::string router_probes = "auto";
    size_t router_query_bits = 16;  // RaBitQ router scan's query: 16-bit tables, 4 or 1 (signs)
    // auto (int8 if the bundle has the router_leaves tier, else rabitq) | int8 | rabitq.
    std::string router_leaves = "auto";
    // The coarse kernel: auto (the first available of amx-bf16, avx512-bf16, fp32) or one of them.
    std::string router_coarse = "auto";
    std::string router_leaf_kernel = "auto";  // int8 leaves: auto | amx | vnni | scalar
    bool ivf_direct = false;                  // the partition IVF backend reads with O_DIRECT
    // The library's typed settings (fetch modes, kernels, scan and I/O choices), handed to each
    // component at load. The searcher reads no process-wide settings.
    settings library;
};

// What every search setting of the run uses, for load-time checks.
struct scan_requirements {
    bool grouped = true;          // every setting has a nonzero group batch
    bool cluster_compact = true;  // every setting uses grouped cluster_compact
};

// Loads the tiers once at construction; search() is const and may run on many teams at once.
class searcher {
public:
    searcher(const serving_inputs&, const serving_config&, const scan_requirements&);
    ~searcher();
    searcher(const searcher&) = delete;
    searcher& operator=(const searcher&) = delete;

    // Returns `options` with the loaded tiers and the reranking settings filled in.
    search::disk_search_options wire(search::disk_search_options options) const;
    // One query on `team` (its workers and scratch). Queries on different teams may run
    // concurrently.
    std::vector<size_t> search(const exec::team& team,
                               const float* query,
                               size_t tokens,
                               size_t k,
                               const search_params& runtime,
                               const search::disk_search_options& options,
                               trace::query_trace* trace = nullptr) const;

    const mvr_index& index() const { return *index_; }

    const search::ivf_tier& stage1() const { return *stage1_; }  // the IVF tier

    const std::shared_ptr<storage::persisted_ivf>& persisted() const { return persisted_; }

    const std::shared_ptr<search::residual_store>& residual() const { return residual_; }

    const std::shared_ptr<search::flat_store>& flat() const { return flat_; }

    const std::string& raw_path() const { return raw_; }

    const std::string& router_index() const { return router_index_; }

    const char* routing_source() const { return routing_source_; }  // int8 | rabitq

    const serving_config& config() const { return config_; }

    double load_ms() const { return load_ms_; }

    // The serving kernels, resolved from the settings against this CPU at load.
    const kernels::kernel_plan& kernels() const { return kernels_; }

private:
    serving_config config_;
    std::string raw_, router_index_;
    const char* routing_source_ = "rabitq";
    std::unique_ptr<mvr_index> index_;
    std::shared_ptr<search::flat_store> flat_;
    std::shared_ptr<search::residual_store> residual_;
    std::shared_ptr<search::residual_store> residual_high_, residual_low_;
    std::shared_ptr<storage::persisted_ivf> persisted_;
    std::unique_ptr<search::ivf_tier> stage1_;
    double load_ms_ = 0;
    kernels::kernel_plan kernels_;
};
}  // namespace mars::search
