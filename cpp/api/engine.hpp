#pragma once
// An opened index with its threads: the one load path behind mars::index (libmars) and the
// benchmark programs mars_search and mars_tune. It resolves the bundle, sets up the threads (a
// worker pool, a team for one query at a time, one caller per lane) and loads the searcher, and
// runs a batch of queries at one setting. It logs the bundle line, [THREADS] and the searcher's
// load lines (core/log.hpp).
#include <cstddef>
#include <memory>
#include <string>
#include "exec/pool.hpp"
#include "exec/team.hpp"
#include "search/schedule/schedule.hpp"
#include "search/searcher.hpp"

namespace mars::api {
class engine {
public:
    // Opens the index in `path` with `config`'s placement, device and kernels, on `threads`
    // threads (0: every CPU this process may use) in `lanes` lanes.
    engine(const std::string& path,
           const search::engine_config& config,
           size_t threads,
           size_t lanes);
    ~engine();
    engine(const engine&) = delete;
    engine& operator=(const engine&) = delete;

    const storage::bundle& bundle() const { return *bundle_.bundle; }

    const search::searcher& searcher() const { return *searcher_; }

    const exec::team& team() const { return *team_; }  // one query at a time

    exec::pool* pool() const { return pool_.get(); }

    const search::engine_config& config() const { return searcher_->config(); }

    size_t threads() const { return threads_; }

    size_t lanes() const { return lanes_; }

    // A batch's request at one setting.
    search::request request(const search::query_settings& settings) const;
    // The lanes' threads: lanes() lanes of threads() / lanes() threads on the pool.
    search::lane_options lane_options() const;
    // One pass over the batch: in lanes when lanes() > 1, else one query at a time on team()
    // (through `around` when given).
    search::pass run(const search::request& request,
                     const search::batch& batch,
                     const search::query_wrapper& around = {}) const;

private:
    search::resolved_bundle bundle_;
    size_t threads_ = 0, lanes_ = 1;
    std::unique_ptr<exec::pool> pool_;
    std::unique_ptr<exec::team> team_;
    std::unique_ptr<search::searcher> searcher_;
};
}  // namespace mars::api
