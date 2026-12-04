// Loads a bundle into a searcher: checks the files, opens the router and the tiers in the
// configured placement, and chooses between full and progressive reranking.
#include "search/searcher.hpp"
#include <fmt/format.h>
#include <unistd.h>
#include <chrono>
#include <stdexcept>
#include "core/io.hpp"
#include "core/print.hpp"
#include "io/fetch.hpp"
#include "io/load_steps.hpp"
#include "io/striped_file.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "search/stages/routing/ivf_router.hpp"
#include "search/stages/routing/rabitq_pg.hpp"
#include "storage/bundle.hpp"
#include "storage/ivf_lookup.hpp"
#include "storage/persisted_ivf.hpp"

using namespace fmt::literals;

namespace mars::search {
resolved_bundle resolve_bundle(const std::string& dir,
                               unsigned residual_bits,
                               const std::map<std::string, std::string>& layouts) {
    if (residual_bits != 4 && residual_bits != 8)
        throw std::invalid_argument("residual bits must be 4 or 8");
    resolved_bundle r;
    r.bundle = std::make_unique<storage::bundle>(dir, layouts);
    r.residual_tier = residual_bits == 8 ? "residual8" : "residual4";
    r.inputs.index = r.bundle->file("rotation.bin");
    r.inputs.doclens = r.bundle->file("documents.bin");
    r.inputs.raw = r.bundle->tier_file(r.residual_tier);
    r.inputs.ivf = r.bundle->tier_file("ivf");
    r.inputs.flat = r.bundle->tier_file("flat");
    r.inputs.router = r.bundle->tier_file("router");
    r.inputs.router_leaves = r.bundle->tier_file("router_leaves");
    r.inputs.ivf_lookup = r.bundle->tier_file("ivf_lookup");
    r.inputs.residual_high = r.bundle->tier_file("residual_hi");
    r.inputs.residual_low = r.bundle->tier_file("residual_lo");
    if (r.inputs.raw.empty() || r.inputs.ivf.empty() || r.inputs.flat.empty() ||
        (r.inputs.router.empty() && r.inputs.router_leaves.empty()))
        throw std::invalid_argument(
            "bundle serving needs a router (router_leaves or router), ivf, flat and " +
            r.residual_tier + " tiers");
    return r;
}

searcher::searcher(const serving_inputs& in,
                   const serving_config& cfg,
                   const scan_requirements& scan)
    : config_(cfg), raw_(in.raw), router_index_(in.router) {
    const auto load_start = std::chrono::steady_clock::now();
    if (cfg.router_leaves != "auto" && cfg.router_leaves != "int8" && cfg.router_leaves != "rabitq")
        throw std::invalid_argument("router leaves must be auto, int8 or rabitq: " +
                                    cfg.router_leaves);
    // The int8 IVF router (router_leaves tier) when the bundle has it, else the RaBitQ router.
    const bool int8_router =
        cfg.router_leaves == "int8" || (cfg.router_leaves == "auto" && !in.router_leaves.empty());
    if (int8_router && in.router_leaves.empty())
        throw std::invalid_argument(
            "--router-leaves int8 needs the bundle's router_leaves tier (router/leaves.sq8.bin: mars_build "
            "router.leaves [\"int8\"])");
    if (!int8_router && in.router.empty())
        throw std::invalid_argument(
            "--router-leaves rabitq needs the bundle's RaBitQ router tier (mars_build router.bits [4])");
    routing_source_ = int8_router ? "int8" : "rabitq";
    const std::string& router_file = int8_router ? in.router_leaves : in.router;
    for (const auto* file : {&in.index, &in.doclens, &in.raw, &in.ivf, &in.flat, &router_file})
        if (file->empty() ||
            (access(file->c_str(), R_OK) && !io::has_stripes(*file)))  // or striped over drives
            throw std::runtime_error("bundle file missing or unreadable: " + *file);
    if (cfg.flat_backend != "disk" && cfg.flat_backend != "resident" && cfg.flat_backend != "ivf")
        throw std::invalid_argument("flat backend must be disk, resident or ivf: " +
                                    cfg.flat_backend);
    if (cfg.flat_backend == "ivf") {
        if (cfg.ivf_backend != "resident")
            throw std::invalid_argument(
                "flat backend ivf gathers records from the resident IVF: it needs the IVF in RAM");
        if (in.ivf_lookup.empty() || access(in.ivf_lookup.c_str(), R_OK))
            throw std::invalid_argument(
                "flat backend ivf needs the bundle's ivf_lookup tier (add it with mars_build --ivf-lookup BUNDLE)");
    }
    // The per-token scan reads buckets only through the IVF in DRAM.
    if (!scan.cluster_compact && cfg.ivf_backend != "resident")
        throw std::invalid_argument("the per-token IVF scan needs MARS_IVF_BACKEND=resident");
    // The index holds only the rotation and the document map. The flat file is checked against
    // them, and it vouches for the residual file (by its codes' hash) and the IVF file (by its
    // fingerprint).
    io::load_timer index_step("index");
    index_ = std::make_unique<mvr_index>(in.index, quantized_payload_mode::RoutingOnly);
    auto& index = *index_;
    index.set_doc_mapping(load_doclens(in.doclens));
    index_step.stop();
    io::load_timer router_step("router");
    std::unique_ptr<search::router_pg> router;
    if (int8_router) {
        namespace leaf = kernels::leaf_int8;
        leaf::kernel kernel = leaf::best_available();
        if (cfg.router_leaf_kernel != "auto") {
            const auto& name = cfg.router_leaf_kernel;
            if (name != "amx" && name != "vnni" && name != "scalar")
                throw std::invalid_argument(
                    "router leaf kernel must be auto, amx, vnni or scalar: " + name);
            kernel = name == "amx"    ? leaf::kernel::amx
                     : name == "vnni" ? leaf::kernel::vnni
                                      : leaf::kernel::scalar;
        }
        // Format 1 tiers (int8-residual) take their coarse layer from the RaBitQ router file.
        auto native = std::make_unique<search::ivf_router>(in.router_leaves, in.router);
        native->set_leaf_kernel(kernel);
        native->set_coarse(search::ivf_coarse::named(cfg.router_coarse));
        print_line(
            ">>> Router int8 IVF (format {format}{buckets}): {bytes} bytes, kernel {kernel}, "
            "coarse {coarse}",
            "format"_a = native->format(),
            "buckets"_a = native->format() == 1 ? ", buckets from the RaBitQ router" : "",
            "bytes"_a = native->bytes(),
            "kernel"_a = leaf::name(kernel),
            "coarse"_a = search::ivf_coarse::name(native->coarse()));
        router = std::make_unique<search::ivf_router_pg>(
            index.ivf->n_clusters,
            index.padded_dim,
            std::move(native),
            search::router_pg::parse_probes(cfg.router_probes));
    } else {
        auto rabitq = std::make_unique<search::rabitq_pg>(index.ivf->n_clusters,
                                                          index.padded_dim,
                                                          router_index_.c_str(),
                                                          cfg.router_probes.c_str());
        rabitq->native->set_scan_query(cfg.router_query_bits);
        rabitq->native->set_coarse(search::ivf_coarse::named(cfg.router_coarse));
        router = std::move(rabitq);
    }
    delete index.ivf->pg_index;  // the IVF owns its proximity_graph
    index.ivf->pg_index = router.release();
    router_step.stop();
    using verify = search::flat_store::verify;
    io::load_timer flat_open("flat.open");
    flat_ = std::make_shared<search::flat_store>(in.flat, index, verify::lean);
    flat_open.stop();
    if (!flat_->ivf_identity())
        throw std::invalid_argument(
            "disk flat file records no IVF fingerprint; rebuild the bundle");
    const auto& lib = cfg.library;
    flat_->use_fetch(io::fetch_config_from(lib));
    kernels_ = kernels::plan_kernels(
        {lib.refine.backend, lib.refine.query_bits, lib.rerank.kernel, lib.rerank.query_bits});
    flat_->use_refine(kernels_.refine, kernels_.refine_query_bits, lib.refine.prefetch);
    if (cfg.flat_backend == "resident") {
        flat_->load_resident();
        print_line(">>> Flat resident: {bytes} bytes", "bytes"_a = flat_->resident_bytes());
    }
    io::load_timer residual_open("residual.open");
    residual_ = std::make_shared<search::residual_store>(raw_, index, flat_->signs_identity());
    residual_open.stop();
    residual_->use_kernel(kernels_.rerank);
    residual_->use_prefetch(lib.rerank.prefetch);
    residual_->use_fetch(io::fetch_config_from(lib));
    if (cfg.rerank_progressive != "off" && cfg.rerank_progressive != "on" &&
        cfg.rerank_progressive != "auto")
        throw std::invalid_argument("progressive reranking (rerank_progressive): off | on | auto");
    // auto: progressive reranking whenever the bundle has the planes, at every index location
    // (in DRAM it was 1.3-3.5% faster than full 8-bit end to end on i7i, LoTTE / HotpotQA / MS MARCO). Full 8-bit reranking without planes, or with --progressive off.
    // Early reads and the int8 high-plane query have automatic rules of their own and are on only
    // in the hybrid placement.
    const bool hybrid = cfg.flat_backend != "disk" && cfg.residual_backend == "disk";
    std::string progressive = cfg.rerank_progressive;
    if (progressive == "auto") {
        progressive =
            !in.residual_high.empty() && !in.residual_low.empty() && !cfg.progressive_split ? "on"
                                                                                            : "off";
        print_line(">>> Rerank: {rerank}",
                   "rerank"_a = progressive == "on" ? "progressive (auto: bundle has planes)"
                                                    : "full 8-bit (auto: no planes)");
    }
    if (progressive == "on") {
        if (in.residual_high.empty() || in.residual_low.empty())
            throw std::invalid_argument(
                "--progressive needs the bundle's residual planes (mars_bundle planes)");
        auto open_plane =
            [&](const std::string& path, const std::string& backend, const char* name) {
                auto plane =
                    std::make_shared<search::residual_store>(path, index, flat_->signs_identity());
                plane->use_kernel(kernels_.rerank);
                plane->use_prefetch(lib.rerank.prefetch);
                plane->use_fetch(io::fetch_config_from(lib));
                if (backend == "resident") {
                    plane->load_resident();
                    print_line(">>> Residual {plane} plane resident: {bytes} bytes",
                               "plane"_a = name,
                               "bytes"_a = plane->resident_bytes());
                } else
                    plane->enable_direct_reads();
                return plane;
            };
        residual_high_ = open_plane(in.residual_high,
                                    cfg.progressive_split               ? "disk"
                                    : cfg.residual_high_backend.empty() ? cfg.residual_backend
                                                                        : cfg.residual_high_backend,
                                    "high");
        residual_low_ = open_plane(
            in.residual_low, cfg.progressive_split ? "disk" : cfg.residual_backend, "low");
        const bool amx = kernels_.rerank == kernels::residual_kernel::amx ||
                         kernels_.rerank == kernels::residual_kernel::amx8;
        const bool high_on_ssd =
            !cfg.progressive_split &&
            (cfg.residual_high_backend.empty() ? cfg.residual_backend
                                               : cfg.residual_high_backend) == "disk";
        const size_t high_query_bits = cfg.progressive_high_query_bits
                                           ? cfg.progressive_high_query_bits
                                       : amx && hybrid && high_on_ssd ? 8
                                                                      : 16;
        // The int8 query is for the high plane's pass only; the 8-bit records rebuilt from both
        // planes keep the rerank's query.
        if (high_query_bits == 8) {
            if (kernels_.rerank != kernels::residual_kernel::amx &&
                kernels_.rerank != kernels::residual_kernel::amx8)
                throw std::invalid_argument(
                    std::string("--progressive-high-query-bits 8 needs the AMX rerank, not ") +
                    kernels::residual_kernel_name(kernels_.rerank));
            residual_high_->use_kernel(kernels::residual_kernel::amx8);
        } else if (high_query_bits != 16) {
            throw std::invalid_argument(
                "progressive reranking: high-plane query bits must be 16 or 8");
        }
        // An emulated split scores the 8-bit tier in DRAM (progressive_bounds::split). Otherwise
        // the 8-bit tier is opened but not read: only its query objects and kernel score the
        // records rebuilt from the planes.
        if (cfg.progressive_split) {
            residual_->load_resident();
            print_line(">>> Residual resident (emulated split {split}): {bytes} bytes",
                       "split"_a = cfg.progressive_split,
                       "bytes"_a = residual_->resident_bytes());
        } else
            residual_->enable_direct_reads();
    } else if (cfg.residual_backend == "resident") {
        residual_->load_resident();
        print_line(">>> Residual resident: {bytes} bytes", "bytes"_a = residual_->resident_bytes());
    } else
        residual_->enable_direct_reads();
    using backend = storage::ivf_backend;
    const uint64_t flat_ivf = flat_->ivf_identity();
    io::load_timer ivf_open("ivf.open");
    persisted_ = std::make_shared<storage::persisted_ivf>(
        in.ivf,
        index,
        cfg.ivf_backend == "partition" ? backend::partition : backend::resident,
        cfg.ivf_direct,
        true,
        &flat_ivf);
    ivf_open.stop();
    persisted_->load_payload();
    if (cfg.flat_backend == "ivf") {
        io::load_timer lookup_step("ivf_lookup");
        auto lookup = std::make_shared<const storage::ivf_lookup>(in.ivf_lookup, *persisted_);
        lookup_step.stop();
        io::load_timer gather_step("flat.from_ivf");
        flat_->use_ivf(persisted_, lookup);
        gather_step.stop();
        print_line(">>> Flat from the resident IVF: lookup {bytes} bytes",
                   "bytes"_a = flat_->lookup_bytes());
    }
    io::load_timer stage1_step("stage1");
    stage1_ = std::make_unique<search::ivf_tier>(index, persisted_);
    stage1_->configure({lib.ivf, lib.partition, io::fetch_config_from(lib), lib.disk.stream});
    stage1_step.stop();
    load_ms_ =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - load_start)
            .count();
}

searcher::~searcher() = default;

// The progressive-reranking settings come from the serving config; the caller's options keep
// their scan and trace choices.

search::disk_search_options searcher::wire(search::disk_search_options options) const {
    options.residual = residual_;
    options.direct_fetch = !residual_->resident();
    options.residual_high = residual_high_;
    options.residual_low = residual_low_;
    options.progressive_z = config_.progressive_z;
    options.gamma = config_.gamma;
    options.rerank_calibrate = config_.rerank_calibrate;
    options.progressive_split = config_.progressive_split;
    options.progressive_reads = config_.progressive_reads;
    options.progressive_early = config_.progressive_early;
    options.progressive_audit = config_.progressive_audit;
    options.progressive_top_m = config_.progressive_top_m;
    options.flat = flat_;
    options.stream = config_.library.disk.stream;
    return options;
}

std::vector<size_t> searcher::search(const exec::team& team,
                                     const float* query,
                                     size_t tokens,
                                     size_t k,
                                     const search_params& runtime,
                                     const search::disk_search_options& options,
                                     trace::query_trace* trace) const {
    return search::search_query(team, *index_, *stage1_, query, tokens, k, runtime, options, trace);
}
}  // namespace mars::search
