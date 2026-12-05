#pragma once
// The search engine that mars_search and mars_tune run: loads an index with each tier in DRAM or
// on SSD (search::searcher), sets up the threads (a worker pool, a team for one query at a time,
// one more per lane), and runs a batch of queries at one search setting.
#include <cstddef>
#include <memory>
#include <string>
#include "exec/pool.hpp"
#include "exec/team.hpp"
#include "search/schedule/schedule.hpp"
#include "search/searcher.hpp"
#include "search_options.hpp"

namespace mars::app {
class engine {
public:
    // Loads o.bundle with o's tiers, threads, lanes, kernels and device, and prints the bundle line
    // and [THREADS], [KERNELS], [LOAD] and [LOAD-STEPS].
    explicit engine(const search_options& options);
    ~engine();
    engine(const engine&) = delete;
    engine& operator=(const engine&) = delete;

    const search::searcher& searcher() const { return *searcher_; }

    const exec::team& team() const { return *team_; }  // one query at a time

    exec::pool* pool() const { return pool_.get(); }

    const search_options& run_options() const { return options_; }

    const search::engine_config& config() const { return searcher_->config(); }

    size_t threads() const { return threads_; }

    const std::string& io() const { return io_; }  // sync, or none (every tier in DRAM)

    const std::string& device() const { return device_; }  // the device profile used

    // A batch's request at one setting.
    search::request request(const search::query_settings& settings) const;
    // The lanes' threads: o.lanes lanes of threads / lanes threads on the pool.
    search::lane_options lane_options() const;
    // One pass over the batch: in lanes when o.lanes > 1, else one query at a time on team()
    // (through `around` when given).
    search::pass run(const search::request& request,
                     const search::batch& batch,
                     const search::query_wrapper& around = {}) const;

private:
    search_options options_;
    search::resolved_bundle bundle_;
    size_t threads_ = 0;
    std::string io_, device_;
    std::unique_ptr<exec::pool> pool_;
    std::unique_ptr<exec::team> team_;
    std::unique_ptr<search::searcher> searcher_;
};

// The process's resident set size now, in KiB.
long current_rss_kib();
}  // namespace mars::app
