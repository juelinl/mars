// mars::index and mars::estimate_memory (include/mars/index.hpp) over search::searcher.
#include "mars/index.hpp"
#include <fmt/format.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <numeric>
#include "api/guard.hpp"
#include "config/settings.hpp"
#include "exec/affinity.hpp"
#include "exec/pool.hpp"
#include "exec/team.hpp"
#include "kernels/registry.hpp"
#include "mars/errors.hpp"
#include "search/schedule/schedule.hpp"
#include "search/searcher.hpp"
#include "search/tuning.hpp"
#include "storage/bundle.hpp"

using namespace fmt::literals;

namespace mars {
namespace {
search::placement internal(location where) {
    return where == location::kDram ? search::placement::kDram : search::placement::kSsd;
}

const char* name(location where) {
    return where == location::kDram ? "ram" : "ssd";
}
}  // namespace

std::string placement::str() const {
    return fmt::format("{},{},{}", name(ivf), name(flat), name(residual));
}

placement placement::parse(const std::string& text) {
    placement result;
    location* parts[] = {&result.ivf, &result.flat, &result.residual};
    size_t start = 0;
    for (size_t i = 0; i < 3; ++i) {
        const size_t end = i < 2 ? text.find(',', start) : text.size();
        const std::string part =
            end == std::string::npos ? std::string() : text.substr(start, end - start);
        if (part == "ram" || part == "dram")
            *parts[i] = location::kDram;
        else if (part == "ssd")
            *parts[i] = location::kSsd;
        else
            throw invalid_argument_error(
                "a placement is three of ram or ssd, for the ivf, flat and residual parts "
                "(e.g. ram,ram,ssd): " +
                text);
        start = end + 1;
    }
    return result;
}

struct index::impl {
    index_info info;
    search::resolved_bundle bundle;
    search::tuning_file tuning;
    std::unique_ptr<exec::pool> pool;
    std::unique_ptr<exec::team> team;  // one query at a time
    std::unique_ptr<search::searcher> searcher;
    std::mutex batch;  // one batch at a time
};

index::index(std::unique_ptr<impl> state) : impl_(std::move(state)) {}

index::~index() = default;

index::index(index&&) noexcept = default;

index& index::operator=(index&&) noexcept = default;

index index::open(const std::string& path, const open_options& options) {
    return api::guarded([&] {
        api::require_cpu();
        auto state = std::make_unique<impl>();
        index_info& info = state->info;
        info.path = path;
        info.placement = options.placement;
        info.threads = options.threads ? options.threads : exec::allowed_cpus().size();
        info.lanes = options.lanes;
        if (!info.lanes || info.lanes > info.threads)
            throw invalid_argument_error(
                fmt::format("lanes must be between 1 and the thread count ({threads}): {lanes}",
                            "threads"_a = info.threads,
                            "lanes"_a = info.lanes));

        search::engine_config config;
        config.ivf = internal(options.placement.ivf);
        config.flat = internal(options.placement.flat);
        config.residual = internal(options.placement.residual);
        std::string device;
        config.device = device_settings::from_values(device_profile(options.device, device));
        config.kernels = {"auto", "auto"};

        state->bundle = search::resolve_bundle(path);
        // Threads: the callers (one per lane) plus the pool's workers; OpenMP regions (loading)
        // use the whole thread count.
        omp_set_dynamic(0);
        omp_set_num_threads(int(info.threads));
        exec::pool::options pool_options;
        pool_options.workers = info.threads > info.lanes ? info.threads - info.lanes : 0;
        state->pool = std::make_unique<exec::pool>(pool_options);
        state->team = std::make_unique<exec::team>(*state->pool, info.threads);
        state->searcher = std::make_unique<search::searcher>(state->bundle.inputs, config);
        state->tuning = search::read_tuning(search::tuning_path(path));

        const auto& bundle = *state->bundle.bundle;
        const auto& shape = state->searcher->shape();
        info.id = bundle.id();
        info.dim = shape.dim;
        info.num_documents = shape.num_docs;
        info.num_tokens = shape.num_tokens;
        info.num_leaves = shape.num_leaves;
        info.kernels = kernels::describe_selection(state->searcher->kernels());
        info.load_ms = state->searcher->load_ms();
        return index(std::move(state));
    });
}

const index_info& index::info() const {
    return impl_->info;
}

search_results index::search(const float* queries,
                             size_t num_queries,
                             const search_settings& settings) const {
    return api::guarded([&] {
        const index_info& info = impl_->info;
        if (num_queries && !queries)
            throw invalid_argument_error("queries is null");
        if (!settings.k)
            throw invalid_argument_error("k must be at least 1");
        // The setting: the tuned one for the recall target, or the knobs given.
        search::query_settings query;
        if (settings.target_recall > 0) {
            if (settings.target_recall > 1)
                throw invalid_argument_error("target_recall must be in (0, 1]");
            const std::string tiers = info.placement.str();
            const auto* entry = search::find_entry(impl_->tuning, tiers, settings.k);
            if (!entry)
                throw invalid_argument_error(fmt::format(
                    "{path} has no tuning for placement {tiers} and k {k}: tune the index first "
                    "(mars_tune)",
                    "path"_a = search::tuning_path(info.path),
                    "tiers"_a = tiers,
                    "k"_a = settings.k));
            const auto& tuned = search::pick_setting(*entry, settings.target_recall);
            query = search::setting(settings.k, tuned.nprobe, tuned.k_doc, tuned.c_shortlist);
            query.gamma = entry->gamma;
        } else {
            if (!settings.n_probe || !settings.k_doc)
                throw invalid_argument_error("n_probe and k_doc must be at least 1");
            if (!(settings.c_shortlist > 0.5 && settings.c_shortlist < 1))
                throw invalid_argument_error("c_shortlist must be in (0.5, 1)");
            query =
                search::setting(settings.k, settings.n_probe, settings.k_doc, settings.c_shortlist);
            if (impl_->tuning.gamma > 0)
                query.gamma = impl_->tuning.gamma;
        }

        search::batch batch;
        batch.queries = queries;
        batch.tokens = info.query_tokens;
        batch.dim = info.dim;
        batch.rows.resize(num_queries);
        std::iota(batch.rows.begin(), batch.rows.end(), size_t(0));
        const search::request request{impl_->searcher.get(), query};

        std::lock_guard<std::mutex> one_batch(impl_->batch);
        search::pass pass;
        if (info.lanes > 1) {
            search::lane_options lanes;
            lanes.lanes = info.lanes;
            lanes.lane_threads = std::max<size_t>(1, info.threads / info.lanes);
            lanes.pool = impl_->pool.get();
            pass = search::lanes(request, batch, lanes);
        } else
            pass = search::sequential(request, batch, *impl_->team);

        search_results results;
        results.num_queries = num_queries;
        results.k = settings.k;
        results.wall_ms = pass.wall_ms;
        results.ids.assign(num_queries * settings.k, -1);
        results.scores.assign(num_queries * settings.k, -std::numeric_limits<float>::infinity());
        for (size_t q = 0; q < num_queries; ++q) {
            const auto& found = pass.queries[q];
            for (size_t i = 0; i < found.ids.size() && i < settings.k; ++i) {
                results.ids[q * settings.k + i] = int64_t(found.ids[i]);
                results.scores[q * settings.k + i] = found.scores[i];
            }
        }
        return results;
    });
}

memory_estimate estimate_memory(const std::string& path) {
    return api::guarded([&] {
        const storage::bundle bundle(path);
        auto bytes_of = [&](const std::string& file) -> uint64_t {
            if (file.empty())
                return 0;
            for (const auto& entry : bundle.files())
                if (bundle.file(entry.path) == file)
                    return entry.bytes;
            return 0;
        };
        memory_estimate estimate;
        estimate.ivf = bytes_of(bundle.tier_file("ivf"));
        estimate.flat = bytes_of(bundle.tier_file("flat"));
        estimate.residual =
            bytes_of(bundle.tier_file("residual_hi")) + bytes_of(bundle.tier_file("residual_lo"));
        estimate.always = bytes_of(bundle.tier_file("router_leaves")) +
                          bytes_of(bundle.file("documents.bin")) +
                          bytes_of(bundle.file("rotation.bin"));
        return estimate;
    });
}
}  // namespace mars
