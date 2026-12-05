// Loads a bundle into a searcher: checks the files and opens the router and the tiers in the
// configured placement.
#include "search/searcher.hpp"
#include <fmt/format.h>
#include <unistd.h>
#include <chrono>
#include <stdexcept>
#include "core/io.hpp"
#include "core/log.hpp"
#include "io/fetch.hpp"
#include "io/load_steps.hpp"
#include "io/striped_file.hpp"
#include "search/one_bit_index.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "search/stages/routing/centroid_router.hpp"
#include "storage/bundle.hpp"
#include "storage/persisted_ivf.hpp"

using namespace fmt::literals;

namespace mars::search {
resolved_bundle resolve_bundle(const std::string& dir,
                               const std::map<std::string, std::string>& layouts) {
    resolved_bundle resolved;
    resolved.bundle = std::make_unique<storage::bundle>(dir, layouts);
    resolved.inputs.rotation = resolved.bundle->file("rotation.bin");
    resolved.inputs.doclens = resolved.bundle->file("documents.bin");
    resolved.inputs.ivf = resolved.bundle->tier_file("ivf");
    resolved.inputs.flat = resolved.bundle->tier_file("flat");
    resolved.inputs.router_leaves = resolved.bundle->tier_file("router_leaves");
    resolved.inputs.residual_high = resolved.bundle->tier_file("residual_hi");
    resolved.inputs.residual_low = resolved.bundle->tier_file("residual_lo");
    if (resolved.inputs.ivf.empty() || resolved.inputs.flat.empty() ||
        resolved.inputs.router_leaves.empty() || resolved.inputs.residual_high.empty() ||
        resolved.inputs.residual_low.empty())
        throw std::invalid_argument(
            "bundle serving needs the router_leaves, ivf, flat, residual_hi and residual_lo tiers "
            "(an index built by mars_build)");
    return resolved;
}

namespace {
// The flat and residual tiers prefetch the record this many documents ahead into L2 when they
// are in DRAM, hiding memory latency.
constexpr size_t kPrefetchAhead = 2;
}  // namespace

searcher::searcher(const serving_inputs& inputs,
                   const engine_config& config,
                   const exec::team& loading)
    : config_(config) {
    const auto load_start = std::chrono::steady_clock::now();
    for (const auto* file : {&inputs.rotation,
                             &inputs.doclens,
                             &inputs.ivf,
                             &inputs.flat,
                             &inputs.router_leaves,
                             &inputs.residual_high,
                             &inputs.residual_low})
        if (file->empty() ||
            (access(file->c_str(), R_OK) && !io::has_stripes(*file)))  // or striped over drives
            throw std::runtime_error("bundle file missing or unreadable: " + *file);
    // The shape (from rotation.bin and the document lengths) and the rotation. The flat file is
    // checked against them, and it vouches for the residual file (by its codes' hash) and the IVF
    // file (by its fingerprint).
    io::load_timer index_step("index");
    {
        auto file = load_rotation_file(inputs.rotation);
        shape_ = std::move(file.shape);
        query_ex_bits_ = file.query_ex_bits;
        rotation_ = std::make_unique<mars::rotation>(std::move(file.rotation));
    }
    shape_.set_document_lengths(load_doclens(inputs.doclens));
    const tier_source source{shape_, *rotation_};
    index_step.stop();
    io::load_timer router_step("router");
    {
        namespace leaf = kernels::leaf_int8;
        const leaf::kernel kernel = config.router_leaf_kernel.value_or(leaf::best_available());
        auto native = std::make_unique<search::ivf_router>(inputs.router_leaves, loading);
        native->set_leaf_kernel(kernel);
        // An explicit coarse kernel is checked against this CPU by name.
        native->set_coarse(search::ivf_coarse::named(
            config.router_coarse ? search::ivf_coarse::name(*config.router_coarse) : "auto"));
        log_info(">>> Router int8 IVF: {bytes} bytes, kernel {kernel}, coarse {coarse}",
                 "bytes"_a = native->bytes(),
                 "kernel"_a = leaf::name(kernel),
                 "coarse"_a = search::ivf_coarse::name(native->coarse()));
        router_ = std::make_unique<search::centroid_router>(
            shape_.num_leaves, shape_.padded_dim, std::move(native), config.router_probes);
    }
    router_step.stop();
    using verify = search::flat_store::verify;
    io::load_timer flat_open("flat.open");
    flat_ = std::make_unique<search::flat_store>(inputs.flat, source, loading, verify::kLean);
    flat_open.stop();
    if (!flat_->ivf_identity())
        throw std::invalid_argument(
            "disk flat file records no IVF fingerprint; rebuild the bundle");
    const auto fetch = io::fetch_config_from(config.device);
    flat_->use_fetch(fetch);
    kernels_ = kernels::plan_kernels(config.kernels);
    flat_->use_refine(kernels_.refine, kPrefetchAhead);
    if (config.flat == placement::kDram) {
        flat_->load_resident(loading);
        log_info(">>> Flat resident: {bytes} bytes", "bytes"_a = flat_->resident_bytes());
    }
    // The residual's two planes, where residual_backend says, and the 8-bit scorer of the records
    // rebuilt from them.
    io::load_timer residual_open("residual.open");
    auto open_plane = [&](const std::string& path, const char* name) {
        auto plane = std::make_unique<search::residual_store>(
            path, source, flat_->signs_identity(), loading);
        plane->use_kernel(kernels_.rerank);
        plane->use_prefetch(kPrefetchAhead);
        plane->use_fetch(fetch);
        if (config.residual == placement::kDram) {
            plane->load_resident(loading);
            log_info(">>> Residual {plane} plane resident: {bytes} bytes",
                     "plane"_a = name,
                     "bytes"_a = plane->resident_bytes());
        } else
            plane->enable_direct_reads();
        return plane;
    };
    residual_high_ = open_plane(inputs.residual_high, "high");
    residual_low_ = open_plane(inputs.residual_low, "low");
    if (residual_high_->residual_bits() != 4 || !residual_high_->scales() ||
        residual_low_->residual_bits() != 4)
        throw std::invalid_argument("the residual planes must be 4-bit, the high one with scales");
    residual_ = std::make_unique<search::residual_store>(*residual_high_, 8);
    residual_->use_kernel(kernels_.rerank);
    residual_->use_prefetch(kPrefetchAhead);
    residual_open.stop();
    // The hybrid's high-plane pass on AMX uses an int8 query (half the tile products; the bounds
    // widen by its rounding error). The 8-bit records rebuilt from both planes keep the rerank's
    // query. Early reads and the int8 high-plane query have automatic rules of their own and are
    // on only in the hybrid placement.
    const bool hybrid = config.flat == placement::kDram && config.residual == placement::kSsd;
    if (kernels_.rerank == kernels::residual_kernel::kAmx && hybrid)
        residual_high_->use_kernel(kernels::residual_kernel::kAmx8);
    using backend = storage::ivf_backend;
    const uint64_t flat_ivf = flat_->ivf_identity();
    io::load_timer ivf_open("ivf.open");
    persisted_ = std::make_unique<storage::persisted_ivf>(
        inputs.ivf,
        shape_source(shape_),
        config.ivf == placement::kSsd ? backend::kPartition : backend::kResident,
        loading,
        config.ivf == placement::kSsd,  // SSD reads with O_DIRECT
        true,
        &flat_ivf);
    ivf_open.stop();
    persisted_->load_payload(loading);
    io::load_timer ivf_step("stage1");
    ivf_ = std::make_unique<search::ivf_store>(shape_, *persisted_);
    ivf_->configure({config.scan, fetch});
    ivf_step.stop();
    context_ = std::make_unique<search_context>(search_context{shape_,
                                                               *rotation_,
                                                               query_ex_bits_,
                                                               *router_,
                                                               *ivf_,
                                                               *flat_,
                                                               *residual_,
                                                               *residual_high_,
                                                               *residual_low_,
                                                               config.top_m,
                                                               config.device.disk.stream,
                                                               config.profile});
    load_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start)
            .count();
}

searcher::~searcher() = default;

std::vector<size_t> searcher::search(const exec::team& team,
                                     const float* query,
                                     size_t tokens,
                                     const query_settings& settings,
                                     trace::query_trace* trace,
                                     std::vector<float>* scores) const {
    return search::search_query(team, *context_, query, tokens, settings, trace, scores);
}
}  // namespace mars::search
