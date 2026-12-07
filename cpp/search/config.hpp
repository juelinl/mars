#pragma once
// What a search runs with, in two parts: the engine_config a searcher is loaded with (fixed for its
// lifetime: where each tier lives, the kernels, the router, how SSD tiers are read) and the
// query_settings of one request (k and the paper's n_probe, K_doc, C_shortlist, C_low). The
// loaded tiers belong to the searcher and never travel in either.
#include <cstddef>
#include <cstdint>
#include <optional>
#include "config/settings.hpp"
#include "kernels/plan.hpp"
#include "kernels/routing/leaf_int8.hpp"
#include "search/ivf_store.hpp"
#include "search/stages/routing/ivf_coarse.hpp"

namespace mars::search {
// Where a tier lives: loaded into DRAM, or read from SSD per query.
enum class placement : uint8_t {
    kDram,
    kSsd
};

const char* placement_name(placement p);  // ram | ssd (mars_search --tiers)

// Load-time choices of a searcher.
struct engine_config {
    // The three tiers' places: the IVF (one-bit codes by leaf), the flat tier (one-bit records by
    // document) and the residual planes. all-DRAM, hybrid (residual on SSD) and all-SSD are the
    // paper's placements.
    // Default: the hybrid (residual planes on SSD, everything else in DRAM).
    placement ivf = placement::kDram, flat = placement::kDram, residual = placement::kSsd;
    // The refinement and reranking kernels, resolved against the CPU at load
    // (kernels::plan_kernels).
    kernels::kernel_request kernels;
    // The router: its int8 leaves' kernel and its coarse kernel (empty: the best this CPU runs),
    // and its coarse clusters per token (0: clamp(n_probe, 32, 256)).
    std::optional<kernels::leaf_int8::kernel> router_leaf_kernel;
    std::optional<ivf_coarse::backend> router_coarse;
    size_t router_probes = 0;
    // Progressive reranking returns its first top_m results in exact 8-bit order (0: all k).
    size_t top_m = 10;
    // Detailed per-stage timing in each query's trace. Per-worker counters overlap, so they do
    // not add up to wall time.
    bool profile = false;
    ivf_scan_settings scan;  // the IVF scan's reduction range and diagnostics
    device_settings device;  // how the SSD tiers are read (the device profile)
};

// One request: k and the setting (one plan row).
struct query_settings {
    size_t k = 100;
    size_t nprobe = 128;  // n_probe: IVF leaves probed per query token
    size_t k_doc = 0;     // K_doc: documents the reduction keeps for refinement; must be set
    // The fixed shortlist (documents reranked from the residual tier), used without C_shortlist.
    size_t shortlist = 300;
    // C_shortlist in (0.5, 1): the query reranks the candidates whose one-bit scores cannot rule
    // them out of the top k at this confidence (adaptive_cut), with error scale gamma (fitted per
    // index by mars_tune). 0 uses `shortlist`.
    double c_shortlist = 0;
    double gamma = 0.23;
    // C_low in (0.5, 1), progressive reranking's per-decision confidence (progressive_bounds): a
    // document skips its low plane only when that skip is right with probability >= C_low.
    double c_low = 0.99;
    // Fitting gamma (mars_tune, apps/calibration.hpp): the shortlist is every candidate, each
    // scored exactly (both planes), and the trace keeps R, S and V of the first 2 x shortlist.
    bool rerank_calibrate = false;
};

// The defaults for one setting: n_probe, K_doc and C_shortlist given, the fixed shortlist
// min(300, K_doc), C_low 0.99.
query_settings setting(size_t k, size_t nprobe, size_t k_doc, double c_shortlist);
}  // namespace mars::search
