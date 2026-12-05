// The opened index the library and the benchmark programs share (api/engine.hpp).
#include "api/engine.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <stdexcept>
#include "core/log.hpp"
#include "exec/affinity.hpp"
#include "storage/bundle.hpp"

using namespace fmt::literals;

namespace mars::api {
engine::engine(const std::string& path,
               const search::engine_config& config,
               size_t threads,
               size_t lanes)
    : threads_(threads ? threads : exec::allowed_cpus().size()), lanes_(lanes) {
    if (!lanes_ || lanes_ > threads_)
        throw std::invalid_argument(
            fmt::format("lanes must be between 1 and the thread count ({threads}): {lanes}",
                        "threads"_a = threads_,
                        "lanes"_a = lanes_));
    bundle_ = search::resolve_bundle(path);
    log_info(">>> Bundle {id}: ivf={ivf} flat={flat} residual planes={residual}",
             "id"_a = bundle_.bundle->id(),
             "ivf"_a = bundle_.bundle->tier_layout("ivf"),
             "flat"_a = bundle_.bundle->tier_layout("flat"),
             "residual"_a = bundle_.bundle->tier_layout("residual_hi"));

    // Threads: the callers (one per lane) plus the pool's workers.
    exec::pool::options pool_options;
    pool_options.workers = threads_ > lanes_ ? threads_ - lanes_ : 0;
    pool_ = std::make_unique<exec::pool>(pool_options);
    team_ = std::make_unique<exec::team>(*pool_, threads_);
    log_info("[THREADS] threads={threads} lanes={lanes} pool_workers={pool_workers}",
             "threads"_a = threads_,
             "lanes"_a = lanes_,
             "pool_workers"_a = pool_->size());

    // Loading runs on every thread, which a team of its own provides (the pool keeps only those
    // the lanes' callers leave); its threads end when the index is open.
    {
        const exec::team loading(threads_);
        searcher_ = std::make_unique<search::searcher>(bundle_.inputs, config, loading);
    }
}

engine::~engine() = default;

search::request engine::request(const search::query_settings& settings) const {
    return {searcher_.get(), settings};
}

search::lane_options engine::lane_options() const {
    search::lane_options options;
    options.lanes = lanes_;
    options.lane_threads = std::max<size_t>(1, threads_ / lanes_);
    options.pool = pool_.get();
    return options;
}

search::pass engine::run(const search::request& request,
                         const search::batch& batch,
                         const search::query_wrapper& around) const {
    if (lanes_ > 1)
        return search::lanes(request, batch, lane_options());
    return search::sequential(request, batch, *team_, around);
}
}  // namespace mars::api
