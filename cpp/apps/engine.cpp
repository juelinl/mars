// The search engine of mars_search and mars_tune (apps/engine.hpp).
#include "engine.hpp"
#include <fmt/format.h>
#include <sys/resource.h>
#include <fstream>
#include <stdexcept>
#include "core/print.hpp"
#include "io/load_steps.hpp"
#include "kernels/registry.hpp"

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
    // SSD reads: io_uring on each query's own threads ("none" when every tier is in DRAM).
    io_ = options.all_ram() ? "none" : "sync";
    const auto config = engine_config_of(options, device_profile(options.device, device_));
    engine_ = std::make_unique<api::engine>(options.bundle, config, options.threads, options.lanes);
    print_tagged("KERNELS",
                 "{selection}",
                 "selection"_a = kernels::describe_selection(searcher().kernels()));
    rusage loaded{};
    getrusage(RUSAGE_SELF, &loaded);
    print_tagged(
        "LOAD",
        "ms={ms:g} rss_kib={rss_kib} peak_rss_kib={peak_rss_kib} tiers={tiers} io={io} "
        "device={device} uring_flags={uring_flags} uring_min_depth={uring_min_depth} "
        "uring_max_depth={uring_max_depth}",
        "ms"_a = searcher().load_ms(),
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
}  // namespace mars::app
