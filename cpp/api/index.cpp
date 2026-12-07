// mars::index (include/mars/index.hpp) over api::engine, the load path the tools share.
#include "mars/index.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <limits>
#include <map>
#include <mutex>
#include <numeric>
#include "api/engine.hpp"
#include "api/guard.hpp"
#include "api/tuner.hpp"
#include "config/settings.hpp"
#include "kernels/registry.hpp"
#include "mars/errors.hpp"
#include "search/query_tokens.hpp"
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
    std::unique_ptr<api::engine> engine;
    search::tuning_file tuning;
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
        search::engine_config config;
        config.ivf = internal(options.placement.ivf);
        config.flat = internal(options.placement.flat);
        config.residual = internal(options.placement.residual);
        std::string device;
        config.device = device_settings::from_values(device_profile(options.device, device));
        config.kernels = {"auto", "auto"};
        state->engine = std::make_unique<api::engine>(path, config, options.threads, options.lanes);
        state->tuning = search::read_tuning(search::tuning_path(path));

        const auto& engine = *state->engine;
        const auto& bundle = engine.bundle();
        const auto& shape = engine.searcher().shape();
        info.threads = engine.threads();
        info.lanes = engine.lanes();
        info.id = bundle.id();
        info.dim = shape.dim;
        info.num_documents = shape.num_docs;
        info.num_tokens = shape.num_tokens;
        info.num_leaves = shape.num_leaves;
        info.kernels = kernels::describe_selection(engine.searcher().kernels());
        info.load_ms = engine.searcher().load_ms();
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
        if (!search::supported_query_tokens(settings.query_tokens))
            throw invalid_argument_error("query_tokens must be 16, 32 or 64");
        // The setting: the tuned one for the recall target, or the knobs given.
        search::query_settings query;
        if (settings.target_recall > 0) {
            if (settings.target_recall > 1)
                throw invalid_argument_error("target_recall must be in (0, 1]");
            const std::string tiers = info.placement.str();
            const auto* entry =
                search::find_entry(impl_->tuning, tiers, settings.k, settings.query_tokens);
            if (!entry)
                throw invalid_argument_error(fmt::format(
                    "{path} has no tuning for placement {tiers}, k {k} and {tokens}-token queries: "
                    "tune the index first (mars_tune)",
                    "path"_a = search::tuning_path(info.path),
                    "tiers"_a = tiers,
                    "k"_a = settings.k,
                    "tokens"_a = settings.query_tokens));
            const auto& tuned = search::pick_setting(*entry, settings.target_recall);
            query = search::setting(settings.k, tuned.nprobe, tuned.k_doc, tuned.c_shortlist);
            query.gamma = entry->gamma;
        } else {
            if (!settings.n_probe || !settings.k_doc)
                throw invalid_argument_error("n_probe and k_doc must be at least 1");
            if (!(settings.c_shortlist > 0.5 && settings.c_shortlist < 1))
                throw invalid_argument_error("c_shortlist must be in (0.5, 1)");
            // Beyond the index's size, a knob means all of it: every leaf, every document.
            query = search::setting(settings.k,
                                    std::min(settings.n_probe, info.num_leaves),
                                    std::min(settings.k_doc, info.num_documents),
                                    settings.c_shortlist);
            if (impl_->tuning.gamma > 0)
                query.gamma = impl_->tuning.gamma;
        }

        search::batch batch;
        batch.queries = queries;
        batch.tokens = settings.query_tokens;
        batch.dim = info.dim;
        batch.rows.resize(num_queries);
        std::iota(batch.rows.begin(), batch.rows.end(), size_t(0));
        std::lock_guard<std::mutex> one_batch(impl_->batch);
        const search::pass pass = impl_->engine->run(impl_->engine->request(query), batch);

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

tuning_result index::tune(const float* queries,
                          size_t num_queries,
                          const int64_t* ground_truth,
                          size_t ground_truth_k,
                          const tune_options& options) {
    return api::guarded([&] {
        const index_info& info = impl_->info;
        if (!queries || !ground_truth || !num_queries)
            throw invalid_argument_error("tuning needs queries and their ground truth");
        if (!options.k || ground_truth_k < options.k)
            throw invalid_argument_error("the ground truth needs at least k documents per query");
        if (!search::supported_query_tokens(options.query_tokens))
            throw invalid_argument_error("query_tokens must be 16, 32 or 64");
        if (!(options.margin >= 0 && options.margin < 1))
            throw invalid_argument_error("margin must be in [0, 1)");
        if (!(options.gamma >= 0))
            throw invalid_argument_error("gamma must be 0 (the index's) or positive");
        std::vector<double> targets = options.targets;
        std::sort(targets.begin(), targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()), targets.end());
        if (targets.empty() || !(targets.front() > 0 && targets.back() <= 1))
            throw invalid_argument_error("each recall target must be in (0, 1]");

        std::vector<size_t> rows(num_queries);
        std::iota(rows.begin(), rows.end(), size_t(0));
        std::map<size_t, std::vector<size_t>> truth;
        for (size_t q = 0; q < num_queries; ++q) {
            auto& ids = truth[q];
            for (size_t i = 0; i < ground_truth_k; ++i) {
                const int64_t id = ground_truth[q * ground_truth_k + i];
                if (id < 0)
                    break;
                ids.push_back(size_t(id));
            }
        }
        api::tune_request request;
        request.k = options.k;
        request.query_tokens = options.query_tokens;
        request.targets = targets;
        request.margin = options.margin;
        request.repeats = options.repeats;
        request.gamma = options.refit_gamma ? "fit"
                        : options.gamma > 0 ? fmt::format("{}", options.gamma)
                                            : "auto";
        request.tiers = info.placement.str();

        std::lock_guard<std::mutex> one_batch(impl_->batch);
        auto outcome = api::tune(*impl_->engine,
                                 info.path,
                                 queries,
                                 info.dim,
                                 std::move(rows),
                                 std::move(truth),
                                 request);
        search::put_entry(outcome.file,
                          api::tuning_entry_of(outcome, request, info.threads, info.lanes, "auto"));
        if (options.write)
            search::write_tuning(outcome.path, outcome.file);
        impl_->tuning = outcome.file;

        tuning_result result;
        result.gamma = outcome.gamma;
        result.gamma_fitted = outcome.fitted;
        for (const auto& target : outcome.targets)
            result.settings.push_back({target.target,
                                       target.required,
                                       target.reachable,
                                       target.nprobe,
                                       target.k_doc,
                                       target.c_shortlist,
                                       target.recall,
                                       target.qps});
        return result;
    });
}
}  // namespace mars
