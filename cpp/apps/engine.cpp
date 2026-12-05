// The search engine of mars_search and mars_tune (apps/engine.hpp).
#include "engine.hpp"
#include <fmt/format.h>
#include <omp.h>
#include <sys/resource.h>
#include <algorithm>
#include <fstream>
#include <stdexcept>
#include "core/print.hpp"
#include "exec/affinity.hpp"
#include "io/load_steps.hpp"
#include "kernels/registry.hpp"
#include "storage/bundle.hpp"

using namespace fmt::literals;

namespace mars::app {
long current_rss_kib() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("VmRSS:", 0) == 0)
            return std::stol(line.substr(6));
    throw std::runtime_error("cannot read process RSS");
}

engine::engine(const search_options& options) : options_(options) {
    threads_ = options.threads ? options.threads : exec::allowed_cpus().size();
    // SSD reads: io_uring on each query's own threads ("none" when every tier is in DRAM).
    io_ = options.all_ram() ? "none" : "sync";
    const auto config = engine_config_of(options, device_profile(options.device, device_));
    bundle_ = search::resolve_bundle(options.bundle);
    print_line(">>> Bundle {id}: ivf={ivf} flat={flat} residual planes={residual}",
               "id"_a = bundle_.bundle->id(),
               "ivf"_a = bundle_.bundle->tier_layout("ivf"),
               "flat"_a = bundle_.bundle->tier_layout("flat"),
               "residual"_a = bundle_.bundle->tier_layout("residual_hi"));

    // Threads: the callers (one per lane) plus the pool's workers. OpenMP regions use the whole
    // thread count.
    omp_set_dynamic(0);
    omp_set_num_threads(int(threads_));
    exec::pool::options pool_options;
    pool_options.workers = threads_ > options.lanes ? threads_ - options.lanes : 0;
    pool_ = std::make_unique<exec::pool>(pool_options);
    team_ = std::make_unique<exec::team>(*pool_, threads_);
    print_tagged("THREADS",
                 "threads={threads} lanes={lanes} pool_workers={pool_workers}",
                 "threads"_a = threads_,
                 "lanes"_a = options.lanes,
                 "pool_workers"_a = pool_->size());

    searcher_ = std::make_unique<search::searcher>(bundle_.inputs, config);
    print_tagged("KERNELS",
                 "{selection}",
                 "selection"_a = kernels::describe_selection(searcher_->kernels()));
    rusage loaded{};
    getrusage(RUSAGE_SELF, &loaded);
    print_tagged(
        "LOAD",
        "ms={ms:g} rss_kib={rss_kib} peak_rss_kib={peak_rss_kib} tiers={tiers} io={io} "
        "device={device} uring_flags={uring_flags} uring_min_depth={uring_min_depth} "
        "uring_max_depth={uring_max_depth}",
        "ms"_a = searcher_->load_ms(),
        "rss_kib"_a = current_rss_kib(),
        "peak_rss_kib"_a = loaded.ru_maxrss,
        "tiers"_a = options.tiers(),
        "io"_a = io_,
        "device"_a = device_,
        "uring_flags"_a = config.device.uring.flags.value_or("none"),
        "uring_min_depth"_a = config.device.uring.depth.value_or(uring_settings::kDefaultDepth),
        "uring_max_depth"_a =
            config.device.uring.max_depth.value_or(uring_settings::kDefaultMaxDepth));
    print_tagged("LOAD-STEPS", "{steps}", "steps"_a = io::describe_load_steps());
    if (config.device.uring.flags &&
        config.device.uring.flags->find("iopoll") != std::string::npos) {
        std::ifstream pool_queue("/sys/module/nvme/parameters/poll_queues");
        size_t n = 0;
        if (!(pool_queue >> n) || !n)
            print_stderr(
                "[WARN] IOPOLL without NVMe poll queues (nvme.poll_queues=0): the drive still "
                "interrupts and nothing is gained; boot with nvme.poll_queues=N");
    }
}

engine::~engine() = default;

search::request engine::request(const search::query_settings& settings) const {
    return {searcher_.get(), settings};
}

search::lane_options engine::lane_options() const {
    search::lane_options l;
    l.lanes = options_.lanes;
    l.lane_threads = std::max<size_t>(1, threads_ / options_.lanes);
    l.pool = pool_.get();
    return l;
}

search::pass engine::run(const search::request& request,
                         const search::batch& batch,
                         const search::query_wrapper& around) const {
    if (options_.lanes > 1)
        return search::lanes(request, batch, lane_options());
    return search::sequential(request, batch, *team_, around);
}
}  // namespace mars::app
