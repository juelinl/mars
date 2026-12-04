#pragma once
// mars_search's command line: the search, where each tier lives, how queries run, and one switch
// per ablation. Defaults are our configuration; each ablation switch names its baselines. Device
// settings (read granularity, coalescing gap, io_uring flags) come from a device profile, not
// from flags. The environment is not read.
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>
#include "config/settings.hpp"

namespace mars::app {
struct search_options {
    std::string bundle, queries;  // the positional arguments: bundle directory, query file
    // Search.
    size_t k = 100, count = 0, first = 0;  // count 0 = every query from `first`
    std::string query_ids;                 // file of query ids (instead of first/count)
    // nprobe: n_probe, IVF leaves per query token; k_doc: K_doc, the documents the reduction
    // keeps for refinement; shortlist: the fixed shortlist, used when the adaptive one is off.
    size_t nprobe = 96, k_doc = 1800, shortlist = 300;
    std::string plan;                    // rows: ID N_PROBE K_DOC [C_SHORTLIST|SHORTLIST [C_LOW]]
    std::string router_probes = "auto";  // router: coarse clusters probed (auto | count)
    size_t router_query_bits = 16;       // RaBitQ router scan query: 16 | 4 | 1
    std::string router_leaves = "auto";  // router: auto (int8 if the bundle has it) | int8 | rabitq
    std::string router_coarse = "auto";  // router coarse GEMM: auto | amx-bf16 | avx512-bf16 | fp32
    std::string router_leaf_kernel = "auto";  // int8 leaves: auto | amx | vnni | scalar
    // Tiers: true = in DRAM, false = on SSD (O_DIRECT reads). Default: the IVF in DRAM, the flat
    // and residual tiers on SSD. flat_ivf: the flat records are gathered from the resident IVF
    // through the bundle's lookup index (--tiers ram,ivf,...; needs ivf_ram).
    bool ivf_ram = true, flat_ram = false, residual_ram = false, flat_ivf = false;
    // Progressive reranking (--progressive) over the 8-bit residual's high and low planes
    // (mars_bundle planes): off | on (score the shortlist from the high plane, and read the
    // low plane only for documents that may cross rank k or reach the top top_m) | auto (the
    // default: on whenever the bundle has planes, else off).
    std::string progressive = "auto";
    size_t top_m = 10;  // --top-m M: the first M results in exact 8-bit order
    // Progressive reranking's bound is the covariance bound (progressive_bounds): the document's
    // high-plane score -+ z sigma_d, with sigma_d from the query tokens' covariance through
    // shared winning tokens.
    // --c-low C: the per-decision rule, under which each skipped low-plane read is
    // wrong with probability below 1 - C (progressive_bounds::confidence; default 0.99). 0: the
    // covariance bound's interval rule at z = progressive_z. A plan row's optional fifth column
    // overrides it per setting (search_params::c_low).
    double c_low = 0.99;
    // The interval rule's width in standard deviations of the dropped low-plane values (not a
    // flag; used with --c-low 0 only).
    static constexpr double progressive_z = 0.5;
    // --c-shortlist C, the confidence C_shortlist of the adaptive shortlist
    // (search::adaptive_cut): each query reranks the candidates that the one-bit refinement
    // cannot rule out of its top k at confidence C, instead of a fixed --shortlist. With C fixed,
    // nprobe and K_doc tune the search. 0, or --shortlist N alone: the fixed shortlist. A plan
    // row's optional fourth column overrides it per setting.
    double c_shortlist = 0.975;
    bool c_shortlist_given = false, shortlist_given = false;
    // The adaptive shortlist's gamma (not a flag; --rerank-calibrate measures it). A
    // different gamma only renames the confidence: the shortlists it can produce are the same.
    double gamma = 0.23;
    // --rerank-calibrate: measure gamma instead (one query at a time, one lane, progressive
    // reranking off). Every candidate is reranked, and the 8-bit score is regressed on the one-bit
    // score with error sd s0 sqrt(V), fitted on the first half of the queries and checked on the
    // second half; prints [CALIBRATE] with gamma = s0 / slope.
    bool rerank_calibrate = false;
    // --fill-missing auto|on|off: missing-token fill (ivf_settings::fill_missing). auto (the
    // default): on wherever the scan supports it (partitioned reduction, bins16, a 4- or 16-bit query).
    std::string fill_missing = "auto";
    bool c_low_given = false;
    std::string progressive_reads =
        "all";  // --progressive-reads all|top-m|none (progressive_bounds::reads)
    std::string progressive_early =
        "auto";  // --progressive-early auto|on|off (progressive_bounds::early)
    size_t progressive_high_query_bits =
        0;  // --progressive-high-query-bits auto|16|8 (0: auto; 8: high plane kernel amx8)
    size_t progressive_split =
        0;  // --progressive-split H: emulate an H-bit high plane (4..7) from the 8-bit tier in RAM
    // --progressive-audit: also score every shortlisted document at 8 bits (which reads every low
    // plane: a diagnostic, not a timing run) and add each query's bounds, decisions and 8-bit
    // scores to its row.
    bool progressive_audit = false;
    // --high-plane ram|ssd: where the high plane lives (empty: with the residual tier).
    std::string high_plane;
    // --progressive-low inline|step (--io pipeline): the low plane's reads run inside the query's step
    // that consumes the high plane (inline: one pipeline step per query, as with full 8-bit
    // reranking) or as a pipeline step of their own (step).
    std::string progressive_low = "inline";
    // Execution.
    size_t threads = 0;  // 0 = every CPU the process may use
    size_t lanes = 1;    // queries (pipelined: pipelines) in flight, threads / lanes each
    size_t pipeline_depth =
        2;  // --io pipeline: most queries in flight per pipeline (deeper adds only latency)
    size_t passes = 1;  // the run is repeated this many times
    size_t warmup =
        0;  // --warmup N: N unmeasured queries at the first setting before the first pass
    // The open loop (--arrival-qps with --arrival-window-s; 0 = closed loop): one Poisson schedule
    // over arrival_warmup_s + arrival_window_s seconds, seeded by arrival_seed, then a drain of at
    // most drain_timeout_s seconds; queries not started by then are reported censored.
    double arrival_qps = 0, arrival_window_s = 0, arrival_warmup_s = 0, drain_timeout_s = 60;
    uint64_t arrival_seed = 1;
    // Ablations: ours first, then the baselines.
    std::string io = "sync";  // sync | pipeline (SSD tiers only)
    std::string reduce =
        "partitioned";  // partitioned | merge (WARP's sorted-list merge) | dense (arrays)
    std::string regroup =
        "bins16";  // bins16 (the scan appends to partitioned bins) | csr (arena, count, scatter)
    size_t range_docs =
        0;  // --range-docs N: documents per reduce range (a power of two <= 65536; 0: 65536)
    std::string reduce_workers =
        "auto";  // --reduce-workers auto|N: reduce slots per query (auto: all its threads)
    std::string scan_query_scale =
        "query";  // 4-bit scan query step: query (one per query) | token (RaBitQ's)
    size_t scan_query_bits =
        4;  // IVF scan query precision: 1 (sign matches) | 4 (RaBitQ's 4-bit query) | 16-bit tables
    std::string kernels = "auto";  // auto | amx | vnni | avx512 | scalar
    std::string refine_kernel,
        rerank_kernel;  // one stage's kernel instead of --kernels' (empty: --kernels')
    std::string amx_schedule =
        "optimized";  // optimized | decode-first | naive (kernels/rerank/residual.hpp)
    std::string dump_shortlist,
        dump_intervals;  // --dump-shortlist / --dump-intervals FILE: error-model records
    // Section 7.3's merge study: the partitioned reduction in two passes (--reduce-passes 2), the
    // dense reduction's document IDs through a table (--dense-ids identity|permuted), and
    // hardware counters per merge and scan (--pmu-events; empty: off).
    size_t reduce_passes = 1;
    std::string reduce_state = "auto";  // --reduce-state auto|64 (the 32-bit state's ablation)
    std::string dense_ids = "direct";
    std::string pmu_events;
    size_t refine_query_bits = 8;  // 8 | 16: query precision of the 1-bit refinement
    // By default, resident records are prefetched two candidates ahead and the resident tiers sit
    // on huge pages: both hide memory latency in refinement and reranking, with the same results.
    size_t refine_prefetch =
        2;  // --refine-prefetch N: resident records prefetched N candidates ahead
    size_t rerank_prefetch =
        2;                   // --rerank-prefetch N: resident residual records, N documents ahead
    bool huge_pages = true;  // --huge-pages on|off: resident tiers on transparent huge pages
    bool lane_siblings =
        false;  // --lane-siblings on: each lane on the fewest cores its threads need
    size_t rerank_query_bits =
        16;                // 16 | 8: query precision of the AMX residual rerank (8 changes scores)
    bool stream = true;    // consume records as their reads complete
    bool coalesce = true;  // merge reads of touching (or nearby) pages
    // Page-mates (flat tier on SSD): also refine the documents whose records lie wholly in the
    // pages read for the candidates; they compete for the shortlist.
    bool page_mates = false;
    bool passthrough = false;  // NVMe passthrough reads (io_uring_cmd; needs root; not on md RAID)
    std::string completions =
        "irq";  // irq (interrupts) | iopoll (polled; needs nvme.poll_queues > 0)
    // Device profile: auto | i7i | generic | a file of MARS_* KEY=VALUE lines.
    std::string device = "auto";
    // Output.
    bool trace = false, trace_candidates = false, route_only = false, profile = false;
    bool print_config = false;

    // Every tier in RAM (no SSD reads; an IVF-sourced flat tier reads nothing).
    bool all_ram() const { return ivf_ram && (flat_ram || flat_ivf) && residual_ram; }

    // The tiers as --tiers spells them, e.g. "ram,ssd,ssd".
    std::string tiers() const {
        auto t = [](bool ram) {
            return ram ? "ram" : "ssd";
        };
        return std::string(t(ivf_ram)) + "," + (flat_ivf ? "ivf" : t(flat_ram)) + "," +
               t(residual_ram);
    }
};

// Parses argv (throws std::invalid_argument with a message; "help" for --help).
search_options parse_search_options(int argc, char** argv);
// The --help text, without a final newline.
const char* search_usage();
// The device profile's MARS_* values (built-in name or file); `resolved` receives the profile
// used ("i7i" for auto on an AWS i7i instance).
std::map<std::string, std::string> device_profile(const std::string& device, std::string& resolved);
// The library settings for a run: the device profile, then the ablation switches.
settings library_settings(const search_options& o,
                          const std::map<std::string, std::string>& profile);
// The options as one JSON object (the [CONFIG] line and --print-config).
std::string options_json(const search_options& o, const std::string& device);
}  // namespace mars::app
