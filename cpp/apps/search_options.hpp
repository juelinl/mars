#pragma once
// mars_search's command line: the search, where each tier lives, how queries run, and what is
// measured. Defaults are the paper's configuration. Device settings (read granularity, coalescing gap, io_uring flags) come from a device profile, not
// from flags. The environment is not read.
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "search/config.hpp"

namespace mars::app {
struct search_options {
    std::string bundle, queries;  // the positional arguments: bundle directory, query file
    // Search.
    size_t k = 100, count = 0, first = 0;  // count 0 = every query from `first`
    std::string query_ids;                 // file of query ids (instead of first/count)
    // nprobe: n_probe, IVF leaves per query token; k_doc: K_doc, the documents the reduction
    // keeps for refinement.
    size_t nprobe = 96, k_doc = 1800;
    std::string plan;  // rows: ID N_PROBE K_DOC [C_SHORTLIST]
    // Tiers: true = in DRAM, false = on SSD (O_DIRECT reads). Default: the IVF in DRAM, the flat
    // and residual tiers on SSD.
    bool ivf_ram = true, flat_ram = true, residual_ram = false;  // hybrid by default
    // --c-shortlist C, the confidence C_shortlist of the adaptive shortlist
    // (search::adaptive_cut): each query reranks the candidates that the one-bit refinement
    // cannot rule out of its top k at confidence C. With C fixed, nprobe and K_doc tune the search.
    // A plan row's optional fourth column overrides it per setting. Reranking itself has fixed
    // rules (search::query_settings' C_low 0.99, the first 10 results in exact 8-bit order).
    double c_shortlist = 0.975;
    // --target T: the setting mars_tune found fastest for Recall@k >= T (INDEX/tuning.json, for
    // these tiers and k); excludes --nprobe, --k-doc, --c-shortlist and --plan. 0: not given.
    double target = 0;
    // The adaptive shortlist's gamma (not a flag): from INDEX/tuning.json when mars_tune fitted
    // one (with --target, the gamma its setting was tuned with), else 0.23. A different gamma only
    // renames the confidence: the shortlists it can produce are the same.
    double gamma = 0.23;
    std::string gamma_source = "built-in";
    // Execution.
    size_t threads = 0;  // 0 = every CPU the process may use
    size_t lanes = 1;    // queries in flight, threads / lanes each
    size_t passes = 1;   // the run is repeated this many times
    size_t warmup =
        0;  // --warmup N: N unmeasured queries at the first setting before the first pass
    // The open loop (--arrival-qps with --arrival-window-s; 0 = closed loop): one Poisson schedule
    // over arrival_warmup_s + arrival_window_s seconds, seeded by arrival_seed, then a drain of at
    // most drain_timeout_s seconds; queries not started by then are reported censored.
    double arrival_qps = 0, arrival_window_s = 0, arrival_warmup_s = 0, drain_timeout_s = 60;
    uint64_t arrival_seed = 1;
    std::string kernels = "auto";  // auto | amx | vnni | avx512 | scalar
    // Device profile: auto | i7i | generic | a file of MARS_* KEY=VALUE lines.
    std::string device = "auto";
    // Output.
    bool trace = false, profile = false;
    bool print_config = false;

    // Every tier in RAM (no SSD reads).
    bool all_ram() const { return ivf_ram && flat_ram && residual_ram; }

    // The tiers as --tiers spells them, e.g. "ram,ram,ssd" (the hybrid default).
    std::string tiers() const {
        auto t = [](bool ram) {
            return ram ? "ram" : "ssd";
        };
        return std::string(t(ivf_ram)) + "," + t(flat_ram) + "," + t(residual_ram);
    }
};

// Parses argv (throws std::invalid_argument with a message; "help" for --help).
search_options parse_search_options(int argc, char** argv);
// The --help text, without a final newline.
const char* search_usage();
// The device profile's MARS_* values (built-in name or file); `resolved` receives the profile
// used ("i7i" for auto on an AWS i7i instance).
std::map<std::string, std::string> device_profile(const std::string& device, std::string& resolved);
// The searcher's load-time configuration for a run: the tiers' places, the kernels (--kernels),
// the device profile's settings (`profile`), and the profile flag.
search::engine_config engine_config_of(const search_options& options,
                                       const std::map<std::string, std::string>& profile);
// The options as one JSON object (the [CONFIG] line and --print-config).
std::string options_json(const search_options& options, const std::string& device);
}  // namespace mars::app
