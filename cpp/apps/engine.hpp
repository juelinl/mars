#pragma once
// The search engine that mars_search and mars_tune run: the library's opened index (api::engine,
// the load path mars::index uses too) at the command line's placement, threads, lanes, kernels
// and device, and the programs' load lines.
#include <cstddef>
#include <memory>
#include <string>
#include "api/engine.hpp"
#include "search_options.hpp"

namespace mars::app {
class engine {
public:
    // Loads o.bundle with o's tiers, threads, lanes, kernels and device (the library logs the
    // bundle line and [THREADS]) and prints [KERNELS], [LOAD] and [LOAD-STEPS].
    explicit engine(const search_options& options);
    ~engine();
    engine(const engine&) = delete;
    engine& operator=(const engine&) = delete;

    const api::engine& shared() const { return *engine_; }  // the library's opened index

    const search::searcher& searcher() const { return engine_->searcher(); }

    const exec::team& team() const { return engine_->team(); }  // one query at a time

    exec::pool* pool() const { return engine_->pool(); }

    const search_options& run_options() const { return options_; }

    const search::engine_config& config() const { return engine_->config(); }

    size_t threads() const { return engine_->threads(); }

    const std::string& io() const { return io_; }  // sync, or none (every tier in DRAM)

    const std::string& device() const { return device_; }  // the device profile used

    // A batch's request at one setting.
    search::request request(const search::query_settings& settings) const {
        return engine_->request(settings);
    }

    // The lanes' threads: o.lanes lanes of threads / lanes threads on the pool.
    search::lane_options lane_options() const { return engine_->lane_options(); }

    // One pass over the batch: in lanes when o.lanes > 1, else one query at a time on team()
    // (through `around` when given).
    search::pass run(const search::request& request,
                     const search::batch& batch,
                     const search::query_wrapper& around = {}) const {
        return engine_->run(request, batch, around);
    }

private:
    search_options options_;
    std::string io_, device_;
    std::unique_ptr<api::engine> engine_;
};

// The process's resident set size now, in KiB.
long current_rss_kib();
}  // namespace mars::app
