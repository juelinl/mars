#pragma once
// The serving engine: loads a bundle and answers queries through search::search_query. It owns
// the index's shape and rotation, its centroid router and the IVF, flat and residual tiers, each in DRAM or on SSD as its
// engine_config says. search() is const and may run concurrently from several query lanes.
// Drivers, option parsing and output live in the apps.
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "kernels/plan.hpp"
#include "search/config.hpp"
#include "search/search.hpp"

namespace mars::storage {
class bundle;
class persisted_ivf;
}  // namespace mars::storage

namespace mars::search {
// A bundle's files (resolve_bundle).
struct serving_inputs {
    std::string rotation;       // rotation.bin
    std::string doclens;        // documents.bin
    std::string ivf, flat;      // persisted IVF, flat tier
    std::string router_leaves;  // the int8 IVF router (router_leaves tier)
    // The 8-bit residual's high and low planes (tiers residual_hi, residual_lo).
    std::string residual_high, residual_low;
};

struct resolved_bundle {
    std::unique_ptr<storage::bundle> bundle;
    serving_inputs inputs;
};

// Finds a bundle's files. `layouts` overrides the served layout of a tier.
resolved_bundle resolve_bundle(const std::string& dir,
                               const std::map<std::string, std::string>& layouts = {});

// Loads the tiers once at construction, on `loading` (which it does not keep); search() is const
// and may run on many teams at once.
class searcher {
public:
    searcher(const serving_inputs&, const engine_config&, const exec::team& loading);
    ~searcher();
    searcher(const searcher&) = delete;
    searcher& operator=(const searcher&) = delete;

    // One query of `tokens` x dim floats on `team` (its workers and scratch): the top k ids, best
    // first, and with `scores` their scores. Queries on different teams may run concurrently.
    std::vector<size_t> search(const exec::team& team,
                               const float* query,
                               size_t tokens,
                               const query_settings& settings,
                               trace::query_trace* trace = nullptr,
                               std::vector<float>* scores = nullptr) const;

    // The index's dimensions, counts and document offsets.
    const corpus_shape& shape() const { return shape_; }

    const search::ivf_store& ivf() const { return *ivf_; }

    const storage::persisted_ivf& persisted() const { return *persisted_; }

    // The 8-bit scorer of the records rebuilt from the planes (it reads nothing).
    const search::residual_store& residual() const { return *residual_; }

    const search::flat_store& flat() const { return *flat_; }

    const engine_config& config() const { return config_; }

    double load_ms() const { return load_ms_; }

    // The serving kernels, resolved from the config against this CPU at load.
    const kernels::kernel_plan& kernels() const { return kernels_; }

private:
    // The searcher owns everything it loads; the stages borrow it through context_. Members are
    // destroyed in reverse order, so whatever borrows another is declared after it.
    engine_config config_;
    corpus_shape shape_;
    std::unique_ptr<mars::rotation> rotation_;
    size_t query_ex_bits_ = 0;
    std::unique_ptr<search::centroid_router> router_;
    std::unique_ptr<search::flat_store> flat_;
    std::unique_ptr<search::residual_store> residual_high_, residual_low_;
    std::unique_ptr<search::residual_store> residual_;  // scores records rebuilt from the planes
    std::unique_ptr<storage::persisted_ivf> persisted_;
    std::unique_ptr<search::ivf_store> ivf_;
    std::unique_ptr<search_context> context_;
    double load_ms_ = 0;
    kernels::kernel_plan kernels_;
};
}  // namespace mars::search
