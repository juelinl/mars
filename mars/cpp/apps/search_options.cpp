// mars_search's option parsing (apps/search_options.hpp): the --help text, the flags and their
// checks, device profiles, and the library settings a run uses.
#include "search_options.hpp"
#include <fmt/format.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

using namespace fmt::literals;

namespace mars::app {
namespace {
// The integer value of `flag` (positive, or nonnegative with zero_ok; at most INT_MAX).
size_t positive(const std::string& flag, const std::string& text, bool zero_ok = false) {
    size_t used = 0;
    unsigned long long n = 0;
    try {
        n = std::stoull(text, &used);
    } catch (...) {
        used = 0;
    }
    if (text.empty() || text[0] == '-' || used != text.size() || (!n && !zero_ok) ||
        n > size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument(flag + " needs a " + (zero_ok ? "nonnegative" : "positive") +
                                    " integer, got " + text);
    return size_t(n);
}

// `text` if it is one of `allowed`, else throws naming them.
std::string choice(const std::string& flag,
                   const std::string& text,
                   std::initializer_list<const char*> allowed) {
    std::string list;
    for (const char* a : allowed) {
        if (text == a)
            return text;
        list += (list.empty() ? "" : "|") + std::string(a);
    }
    throw std::invalid_argument(flag + " must be " + list + ", got " + text);
}

bool on_off(const std::string& flag, const std::string& text) {
    return choice(flag, text, {"on", "off"}) == "on";
}

std::string quote(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\')
            out += '\\';
        out += c;
    }
    return out + "\"";
}
}  // namespace

const char* search_usage() {
    return R"(Usage: mars_search BUNDLE QUERIES [options]

Search
  --nprobe N          n_probe: IVF leaves per query token (96)
  --k-doc N           K_doc: documents kept after the IVF scan and reduce for
                      document-level filtering (1800)
  --shortlist N       a fixed shortlist: documents reranked with the residual tier,
                      instead of the adaptive shortlist (--c-shortlist)
  --k N               results per query (100)
  --plan FILE         several settings, rows "ID N_PROBE K_DOC"; an optional fourth
                      column overrides C_shortlist (a decimal in (0.5, 1)) or reranks
                      a fixed number (an integer); an optional fifth overrides C_low
  --queries N         run N queries (default: all) starting at --first Q (0)
  --query-ids FILE    run these query ids instead
  --router-probes N|auto
                      router: coarse clusters probed per token (auto: clamp(nprobe,
                      32, 256))
  --router-leaves auto|int8|rabitq
                      the router (auto: int8 if the bundle has its router_leaves
                      tier, else rabitq): int8, the int8 IVF router, scores every
                      leaf of the probed clusters with an int8 query (AMX tiles,
                      VNNI); rabitq, the RaBitQ router (the bundle's router tier:
                      mars_build router.bits), its 1-bit scan and refinement
  --router-coarse auto|amx-bf16|avx512-bf16|fp32
                      router coarse GEMM (auto: amx-bf16 > avx512-bf16 > fp32); bf16
                      shortlists 2 x router probes clusters per token, re-ranked in FP32
  --router-leaf-kernel auto|amx|vnni|scalar
                      int8 router: the score kernel (auto: amx > vnni > scalar)
  --router-query-bits 16|4|1
                      RaBitQ router: the leaf scan's query precision (16): 16-bit
                      tables, RaBitQ's 4-bit query or the query's signs (up to four
                      tokens per code load; refined leaves exact)
Tiers
  --tiers I,F,R       where the IVF, flat and residual tiers live: ram or ssd
                      each (ram,ssd,ssd); ssd,ssd,ssd for all on SSD,
                      ram,ram,ram for all in RAM. The flat tier may also be
                      ivf: its records gathered from the IVF in RAM through
                      the bundle's ivf_lookup tier (ram,ivf,ssd; no flat reads)
  --progressive auto|on|off
                      progressive reranking (on): rerank from the 8-bit residual's high
                      and low planes (mars_bundle planes): the shortlist scored from
                      the high plane, the low plane read only for documents whose upper
                      bound reaches the k-th lower bound; the residual tier's place
                      (--tiers) is the low plane's. off: full 8-bit reranking. auto
                      (default): on whenever the bundle has planes, at every index
                      location, else off
  --top-m M           with progressive reranking, only the first M results in exact
                      8-bit order: ranks M+1..k ordered by the high plane's estimate
                      (10; k: all)
  --c-low C           C_low, with progressive reranking: read a document's low plane
                      unless its skip (out or in) is right with probability >= C under
                      the covariance bound (the document's high-plane score -+ z
                      sigma_d, sigma_d from the query tokens' covariance through shared
                      winning tokens), comparing it with the documents ranked k, k+1
                      and m (default 0.99); 0: the bound's interval rule at z 0.5
  --c-shortlist C     C_shortlist, the adaptive shortlist: rerank each query's
                      candidates whose 1-bit score is within z(C) gamma sqrt(V) of its
                      k-th best (V from the query-token pairs sharing a 1-bit winning
                      token, at the k-th and the k best's mean), at least k; C in
                      (0.5, 1), e.g. 0.95, 0.975, 0.99 (default 0.975); 0: the fixed
                      --shortlist (300)
  --fill-missing auto|on|off
                      rank the IVF candidates by the scan score with missing query
                      tokens filled in: each query token the candidate has no
                      positive pair for adds 0.5 x the mean of the token's kept
                      scan scores instead of 0. Folded into the merge's sums.
                      auto (default): on with the bucket scan, the partitioned
                      reduction, bins16 regroup and a 4- or 16-bit query
  --rerank-calibrate  measure gamma, the adaptive shortlist's error scale, on these
                      queries (one at a time, progressive reranking off): every
                      candidate reranked at 8 bits, the 8-bit score regressed on
                      the 1-bit score (slope a) over the 2 x SHORTLIST best by
                      1-bit score, the error sd s0 sqrt(V) fitted on the first
                      half of the queries and checked on the second; prints
                      [CALIBRATE] per setting with the measured gamma =
                      s0 / a (built in: 0.23; 200 queries fix it to about +-1.5%)
  --progressive-reads all|top-m|none
                      with progressive reranking, which documents read their low
                      plane: all that may cross rank k or reach the top m (default;
                      the 8-bit set) | top-m: only those that may reach the top m |
                      none
  --progressive-early auto|on|off
                      with progressive reranking, read low planes while the high plane
                      is still arriving: a document whose upper bound reaches the
                      running m-th lower bound, or (late in the high round) may cross
                      rank k, has its low plane read at once instead of after the whole
                      high plane; the same results. auto (default): on when the flat
                      tier is in DRAM and the high plane is read from SSD (the hybrid
                      placement)
  --progressive-high-query-bits auto|16|8
                      with progressive reranking, the query precision of the high
                      plane's pass: 8 is an int8 query on AMX (half the tile products;
                      the bounds widen by its rounding error); the low-plane documents
                      are still rescored at --rerank-query-bits. auto (default): 8 with
                      the AMX rerank in the hybrid placement (high plane read from SSD),
                      else 16
  --progressive-split H
                      with progressive reranking, emulate an H-bit high plane (4..7)
                      from the 8-bit residual in RAM instead of reading the planes: a
                      study (exact decisions and low-plane counts; not its bytes or
                      time)
  --progressive-audit with progressive reranking, also score every shortlisted
                      document at 8 bits (reads every low plane: a study, not a timing
                      run) and add each query's bounds, decisions and 8-bit scores to
                      its row
  --high-plane ram|ssd
                      where the high plane lives (default: with the low plane)
  --progressive-low inline|step
                      --io pipeline: read the low plane inside the step that scores the
                      high plane (inline; one pipeline step per query, depth 2 hides
                      the high plane's reads) or as a step of its own (step; depth 3)
Execution
  --threads N         worker threads (default: every allowed CPU)
  --lanes N           queries (pipelines, with --io pipeline) in flight (1);
                      each gets threads / lanes threads
  --pipeline-depth N  --io pipeline: at most N queries in flight per pipeline
                      (2; on the i7i, 3 or 4 gave the same throughput at ~35%
                      higher median latency)
  --passes N          repeat the run (1)
  --warmup N          before the first pass, run the first N queries at the
                      first setting unmeasured (no rows, no counters): keeps
                      a fresh process's start-up cost out of the numbers (0;
                      at least --lanes, e.g. 500 at 96 lanes)
  --arrival-qps X     open loop: Poisson arrivals at X queries/s (with
                      --arrival-window-s), run in --lanes lanes; a query starts
                      no earlier than its arrival and its latency counts from
                      the arrival (waiting for a free lane included)
  --arrival-window-s W  the measurement window: one arrival schedule over
                      --arrival-warmup-s (0) + W seconds, cycling through the
                      queries; rows mark the arrivals inside the window
  --arrival-warmup-s S  arrivals before the window (0)
  --drain-timeout-s D after the window, run what has arrived for at most D
                      seconds (60); the rest is reported censored
  --arrival-seed N    the arrival schedule's seed (1)
Ablations (defaults are ours; the other values are the baselines)
  --io sync|pipeline
                      SSD reads: io_uring on the query's threads (ours; more
                      threads than CPUs overlap reads with compute) |
                      cross-query pipeline
  --reduce partitioned|merge|dense
                      how the merge turns token matches into document scores:
                      partitioned document-score reduction, by document range
                      over the query's threads (ours) | WARP's sorted-list
                      merge | dense arrays indexed by document ID, as
                      Chimera's (generation-stamped per-token maxima and sums
                      per thread)
  --regroup bins16|csr
                      the partitioned reduction's input: bins16, the
                      partitioned bins (ours): the scan kernels append each
                      match to its (document range, query token) bin as they
                      score, 4-byte entries with 16-bit scores (ceil(score *
                      65535 / the query's score bound)) | csr, an arena of
                      per-bucket runs, counted and scattered into CSR after
                      the scan
  --scan-query-bits 1|4|16
                      IVF scan query precision: the query's signs (score =
                      sign matches - 64, 8-bit FastScan tables) | RaBitQ's
                      4-bit query (symmetric, 8-bit tables, 16-bit sums;
                      scores in the 16-bit path's units; the default, with
                      every regroup and reduction) | 16-bit FastScan tables
                      of the query
  --scan-query-scale query|token
                      4-bit scan query step: one step for all the query's
                      tokens (the default: exact integer scores and no
                      factor, as the 1-bit query; identical candidates
                      across reductions) | RaBitQ's per-token step (with
                      stored factors when the codes have them)
  --range-docs N      documents per reduce range (bins and arrays are kept per
                      range): a power of two, 1024 to 65536 (65536)
  --reduce-workers auto|N
                      partitioned reduction slots per query: auto (all the query's
                      threads) | at most N
  --reduce-passes 1|2 the partitioned reduction (bins16) in one fused
                      pass per range (1) or two: per-token maxima, then sums
  --reduce-state auto|64
                      the fused bins16 reduction's state per document: auto =
                      32-bit when the scan's scores are exact and fit, else
                      64-bit | 64 = always 64-bit; same results
  --dense-ids direct|identity|permuted
                      with --reduce dense, the arrays' index: the document ID
                      (direct) | the ID through an identity table | through a
                      random permutation (seed 1), mapped back for the top k
  --kernels auto|amx|vnni|avx512|scalar
                      refine and rerank kernels (auto: the best available);
                      vnni: AVX-512 VNNI wherever a stage has it: refine vnni,
                      rerank vnni and int8 router leaves vnni (unless
                      --router-leaf-kernel is given)
  --refine-kernel lut|amx|vnni|auto
                      (vnni: the AMX kernel's int8/int16 query and scores on
                      AVX-512 VNNI, bit for bit; auto: amx, else lut)
  --amx-schedule optimized|decode-first|naive
                      the AMX refine/rerank kernels' schedule (equal
                      scores): blocks decoded as first used, paired
                      4-bit blocks, maxima folded as tiles are stored |
                      every block decoded first | the straightforward
                      reference (decode all, one block per product, all
                      scores stored, a separate MaxSim pass)
  --rerank-kernel blocked|pairwise|rabitq|vnni|amx|auto
                      one stage's kernel instead of the one --kernels picks
                      (per-stage instruction-set ablations)
  --refine-query-bits 8|16
                      query precision of the 1-bit refinement (8): int8
                      query and 8-bit FastScan tables (half the AMX products
                      / table lookups of 16; recall unchanged on hotpot and
                      lotte), or int16 query and 16-bit tables
  --refine-prefetch N with the flat tier in RAM, prefetch the record N candidates ahead
                      of the one being scored (2; 0: none)
  --rerank-prefetch N with the residual tier in RAM, prefetch the record N shortlist
                      documents ahead of the one being reranked (2; 0: none)
  --huge-pages on|off resident tiers (buffers of 64 MiB or more) on transparent huge
                      pages (on)
  --lane-siblings on|off  pin each lane's threads to as few physical cores as
                      they need, hyperthread by hyperthread (96 x 48: a query's 2
                      threads share a core; 96 x 24: two cores per lane; 96 x 96:
                      lanes l and l + 48 on core l's two hyperthreads)
  --rerank-query-bits 16|8
                      query precision of the residual rerank (16): 8 is an
                      int8 query on AMX (half the tile products; needs
                      --kernels amx or auto on an AMX machine; changes scores)
  --stream on|off     consume records as their reads complete (on)
  --coalesce on|off   merge reads of touching or nearby pages (on)
  --page-mates on|off with the flat tier on SSD, also refine the documents
                      whose records lie wholly in the pages the candidates'
                      reads cover; they compete for the shortlist (off)
  --completions irq|iopoll
                      how read completions are noticed (irq): interrupts, or
                      IOPOLL (the worker polls the drive; no interrupts; needs
                      NVMe poll queues: boot with nvme.poll_queues=N)
  --passthrough on|off
                      NVMe passthrough reads (off): NVMe read commands on the
                      drive's /dev/ngXnY, bypassing the block layer (needs
                      root; not under md RAID); same device limits, less CPU
                      per read
Device
  --device auto|i7i|generic|FILE
                      read granularity, coalescing gap, io_uring flags (auto:
                      i7i on an AWS i7i instance, else generic); FILE holds
                      MARS_* KEY=VALUE lines, the library settings (e.g.
                      MARS_DIRECT_ALIGN=4096, MARS_URING_FLAGS=fixed_file)
Output (one JSON row per query on stdout)
  --trace             also print each query's shortlist
  --trace-candidates  also print each query's candidates
  --route-only        route only (prints each query's IVF buckets and each
                      token's buckets)
  --profile           detailed stage timing
  --dump-shortlist FILE
                      the adaptive shortlist's error model: per query, each shortlisted
                      document's refinement and 8-bit scores and V as the deployed
                      shortlist computes it (binary records; residual
                      tier in RAM, 8-bit rerank, one lane, --warmup 0)
  --dump-intervals FILE
                      the progressive rerank's error model: per query, its tokens'
                      interval widths and Gram matrix, and per shortlisted document and
                      token the high plane's winner, its scores and interval endpoints
                      at z 0.25-3 (binary records; --progressive on --progressive-split
                      4 --progressive-audit, one lane, --warmup 0)
  --pmu-events E1,E2,E3
                      hardware counters (Linux perf_event, user mode): cycles,
                      instructions and three events (raw configs, umask << 8 |
                      event, or l1d for L1D read misses) per thread, summed
                      over every thread per query, scan, merge and append; a
                      [PMU] line per pass (needs perf_event_paranoid <= 2)
  --print-config      print the effective configuration and exit)";
}

search_options parse_search_options(int argc, char** argv) {
    search_options o;
    std::vector<std::string> positional;
    bool leaf_kernel_given =
        false;  // --kernels vnni picks the router leaf kernel only when this is not given
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i], value;
        if (arg == "-h" || arg == "--help")
            throw std::invalid_argument("help");
        if (arg.rfind("--", 0) != 0) {
            positional.push_back(arg);
            continue;
        }
        const auto eq = arg.find('=');
        bool has_value = eq != std::string::npos;
        if (has_value) {
            value = arg.substr(eq + 1);
            arg.resize(eq);
        }
        auto flag = [&](const char* name) {
            return arg == name;
        };
        // Flags without a value.
        if (flag("--trace") || flag("--trace-candidates") || flag("--route-only") ||
            flag("--profile") || flag("--print-config") || flag("--progressive-audit") ||
            flag("--rerank-calibrate")) {
            if (has_value)
                throw std::invalid_argument(arg + " takes no value");
            (flag("--trace")               ? o.trace
             : flag("--trace-candidates")  ? o.trace_candidates
             : flag("--route-only")        ? o.route_only
             : flag("--profile")           ? o.profile
             : flag("--progressive-audit") ? o.progressive_audit
             : flag("--rerank-calibrate")  ? o.rerank_calibrate
                                           : o.print_config) = true;
            continue;
        }
        if (!has_value) {
            if (i + 1 >= argc)
                throw std::invalid_argument(arg + " needs a value");
            value = argv[++i];
        }
        if (flag("--nprobe"))
            o.nprobe = positive(arg, value);
        else if (flag("--k-doc"))
            o.k_doc = positive(arg, value);
        else if (flag("--shortlist")) {
            o.shortlist = positive(arg, value);
            o.shortlist_given = true;
        } else if (flag("--k"))
            o.k = positive(arg, value);
        else if (flag("--plan"))
            o.plan = value;
        else if (flag("--queries"))
            o.count = positive(arg, value);
        else if (flag("--first"))
            o.first = positive(arg, value, true);
        else if (flag("--query-ids"))
            o.query_ids = value;
        else if (flag("--router-probes"))
            o.router_probes = value == "auto" ? value : std::to_string(positive(arg, value));
        else if (flag("--router-query-bits"))
            o.router_query_bits = std::stoul(choice(arg, value, {"16", "4", "1"}));
        else if (flag("--router-leaves"))
            o.router_leaves = choice(arg, value, {"auto", "int8", "rabitq"});
        else if (flag("--router-coarse"))
            o.router_coarse = choice(arg, value, {"fp32", "amx-bf16", "avx512-bf16", "auto"});
        else if (flag("--router-leaf-kernel")) {
            o.router_leaf_kernel = choice(arg, value, {"auto", "amx", "vnni", "scalar"});
            leaf_kernel_given = true;
        } else if (flag("--tiers")) {
            std::vector<std::string> parts;
            std::stringstream in(value);
            for (std::string part; std::getline(in, part, ',');)
                parts.push_back(choice(arg, part, {"ram", "ssd", "ivf"}));
            if (parts.size() != 3)
                throw std::invalid_argument("--tiers needs three values (IVF,FLAT,RESIDUAL)");
            if (parts[0] == "ivf" || parts[2] == "ivf")
                throw std::invalid_argument(
                    "--tiers: ivf is a location of the flat tier only (e.g. ram,ivf,ssd)");
            if (parts[1] == "ivf" && parts[0] != "ram")
                throw std::invalid_argument(
                    "--tiers: a flat tier gathered from the IVF needs the IVF in RAM (ram,ivf,...)");
            o.ivf_ram = parts[0] == "ram";
            o.flat_ram = parts[1] == "ram";
            o.flat_ivf = parts[1] == "ivf";
            o.residual_ram = parts[2] == "ram";
        } else if (flag("--progressive"))
            o.progressive = choice(arg, value, {"auto", "on", "off"});
        else if (flag("--top-m"))
            o.top_m = positive(arg, value);
        else if (flag("--c-low")) {
            size_t used = 0;
            try {
                o.c_low = std::stod(value, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (used != value.size() || !(o.c_low == 0 || (o.c_low > 0.5 && o.c_low < 1)))
                throw std::invalid_argument("--c-low must be 0 (the interval rule) or in (0.5, 1)");
            o.c_low_given = true;
        } else if (flag("--c-shortlist")) {
            size_t used = 0;
            try {
                o.c_shortlist = std::stod(value, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (used != value.size() ||
                !(o.c_shortlist == 0 || (o.c_shortlist > 0.5 && o.c_shortlist < 1)))
                throw std::invalid_argument(
                    "--c-shortlist must be 0 (the fixed shortlist) or in (0.5, 1)");
            o.c_shortlist_given = true;
        } else if (flag("--fill-missing")) {
            o.fill_missing = choice(arg, value, {"auto", "on", "off"});
        } else if (flag("--progressive-split")) {
            o.progressive_split = positive(arg, value);
            if (o.progressive_split < 4 || o.progressive_split > 7)
                throw std::invalid_argument("--progressive-split needs 4..7");
        } else if (flag("--progressive-reads"))
            o.progressive_reads = choice(arg, value, {"all", "top-m", "none"});
        else if (flag("--progressive-early"))
            o.progressive_early = choice(arg, value, {"auto", "on", "off"});
        else if (flag("--progressive-high-query-bits"))
            o.progressive_high_query_bits =
                value == "auto" ? 0 : std::stoul(choice(arg, value, {"auto", "16", "8"}));
        else if (flag("--high-plane"))
            o.high_plane = choice(arg, value, {"ram", "ssd"});
        else if (flag("--progressive-low"))
            o.progressive_low = choice(arg, value, {"inline", "step"});
        else if (flag("--threads"))
            o.threads = positive(arg, value);
        else if (flag("--lanes"))
            o.lanes = positive(arg, value);
        else if (flag("--pipeline-depth"))
            o.pipeline_depth = positive(arg, value);
        else if (flag("--passes"))
            o.passes = positive(arg, value);
        else if (flag("--warmup"))
            o.warmup = std::stoul(value);
        else if (flag("--arrival-qps") || flag("--arrival-window-s") ||
                 flag("--arrival-warmup-s") || flag("--drain-timeout-s")) {
            size_t used = 0;
            double x = 0;
            try {
                x = std::stod(value, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            const bool zero_ok = flag("--arrival-warmup-s");
            if (used != value.size() || !std::isfinite(x) || x < 0 || (x == 0 && !zero_ok))
                throw std::invalid_argument(
                    arg + (zero_ok ? " needs a number >= 0" : " needs a positive number"));
            (flag("--arrival-qps")        ? o.arrival_qps
             : flag("--arrival-window-s") ? o.arrival_window_s
             : flag("--arrival-warmup-s") ? o.arrival_warmup_s
                                          : o.drain_timeout_s) = x;
        } else if (flag("--arrival-seed"))
            o.arrival_seed = positive(arg, value);
        else if (flag("--io"))
            o.io = choice(arg, value, {"pipeline", "sync"});
        else if (flag("--reduce"))
            o.reduce = choice(arg, value, {"partitioned", "merge", "dense"});
        else if (flag("--scan-query-bits"))
            o.scan_query_bits = std::stoul(choice(arg, value, {"16", "4", "1"}));
        else if (flag("--scan-query-scale"))
            o.scan_query_scale = choice(arg, value, {"query", "token"});
        else if (flag("--regroup"))
            o.regroup = choice(arg, value, {"bins16", "csr"});
        else if (flag("--range-docs")) {
            o.range_docs = std::stoul(value);
            if (o.range_docs < 1024 || o.range_docs > 65536 || (o.range_docs & (o.range_docs - 1)))
                throw std::invalid_argument(
                    "--range-docs must be a power of two from 1024 to 65536");
        } else if (flag("--reduce-workers")) {
            if (value != "auto" && (value.find_first_not_of("0123456789") != std::string::npos ||
                                    std::stoul(value) == 0))
                throw std::invalid_argument("--reduce-workers must be auto or a positive count");
            o.reduce_workers = value;
        } else if (flag("--reduce-passes"))
            o.reduce_passes = std::stoul(choice(arg, value, {"1", "2"}));
        else if (flag("--reduce-state"))
            o.reduce_state = choice(arg, value, {"auto", "64"});
        else if (flag("--dense-ids"))
            o.dense_ids = choice(arg, value, {"direct", "identity", "permuted"});
        else if (flag("--pmu-events")) {
            if (std::count(value.begin(), value.end(), ',') != 2)
                throw std::invalid_argument("--pmu-events takes three events: E1,E2,E3");
            o.pmu_events = value;
        } else if (flag("--dump-shortlist"))
            o.dump_shortlist = value;
        else if (flag("--dump-intervals"))
            o.dump_intervals = value;
        else if (flag("--amx-schedule"))
            o.amx_schedule = choice(arg, value, {"optimized", "decode-first", "naive"});
        else if (flag("--refine-kernel"))
            o.refine_kernel = choice(arg, value, {"lut", "rabitq-lut", "amx", "vnni", "auto"});
        else if (flag("--rerank-kernel"))
            o.rerank_kernel =
                choice(arg, value, {"blocked", "pairwise", "rabitq", "vnni", "amx", "auto"});
        else if (flag("--kernels"))
            o.kernels = choice(arg, value, {"auto", "amx", "vnni", "avx512", "scalar"});
        else if (flag("--refine-query-bits"))
            o.refine_query_bits = std::stoul(choice(arg, value, {"8", "16"}));
        else if (flag("--refine-prefetch"))
            o.refine_prefetch = std::stoul(value);
        else if (flag("--rerank-prefetch"))
            o.rerank_prefetch = std::stoul(value);
        else if (flag("--huge-pages"))
            o.huge_pages = on_off(arg, value);
        else if (flag("--lane-siblings"))
            o.lane_siblings = on_off(arg, value);
        else if (flag("--rerank-query-bits"))
            o.rerank_query_bits = std::stoul(choice(arg, value, {"16", "8"}));
        else if (flag("--stream"))
            o.stream = on_off(arg, value);
        else if (flag("--coalesce"))
            o.coalesce = on_off(arg, value);
        else if (flag("--page-mates"))
            o.page_mates = on_off(arg, value);
        else if (flag("--passthrough"))
            o.passthrough = on_off(arg, value);
        else if (flag("--completions")) {
            if (value != "irq" && value != "iopoll")
                throw std::invalid_argument("--completions must be irq or iopoll");
            o.completions = value;
        } else if (flag("--device"))
            o.device = value;
        else
            throw std::invalid_argument("unknown option " + arg + " (--help lists them)");
    }
    if (o.print_config && positional.empty())
        return o;
    if (positional.size() != 2)
        throw std::invalid_argument("expected BUNDLE QUERIES (--help for usage)");
    o.bundle = positional[0];
    o.queries = positional[1];
    if (o.shortlist < o.k || o.shortlist > o.k_doc)
        throw std::invalid_argument("needs K <= SHORTLIST <= K_DOC");
    if (!o.query_ids.empty() && o.first)
        throw std::invalid_argument("--query-ids and --first exclude each other");
    if (o.shortlist_given && o.c_shortlist_given && o.c_shortlist > 0)
        throw std::invalid_argument(
            "--shortlist (fixed) and --c-shortlist (adaptive) exclude each other");
    if (o.shortlist_given && !o.c_shortlist_given)
        o.c_shortlist = 0;
    if (o.rerank_calibrate) {
        if (o.c_shortlist_given && o.c_shortlist > 0)
            throw std::invalid_argument(
                "--rerank-calibrate measures gamma: not with --c-shortlist");
        o.c_shortlist = 0;  // every candidate is reranked (plan rows' confidences are ignored too)
        if (o.io == "pipeline" || o.lanes > 1)
            throw std::invalid_argument(
                "--rerank-calibrate runs one query at a time (--io sync, one lane)");
        if (o.progressive == "on")
            throw std::invalid_argument(
                "--rerank-calibrate scores every candidate at 8 bits: not with progressive reranking");
        o.progressive = "off";
    }
    if (o.reduce_passes == 2 && (o.reduce != "partitioned" || o.regroup != "bins16"))
        throw std::invalid_argument(
            "--reduce-passes 2 needs --reduce partitioned --regroup bins16");
    if (o.dense_ids != "direct" && o.reduce != "dense")
        throw std::invalid_argument("--dense-ids needs --reduce dense");
    if (!o.dump_shortlist.empty() || !o.dump_intervals.empty()) {
        // The records carry no query id: one query at a time, in query order, and no warm-up
        // queries among them.
        if (o.io == "pipeline" || o.lanes > 1 || o.warmup > 0)
            throw std::invalid_argument(
                "--dump-shortlist and --dump-intervals run one query at a time "
                "(one lane, --io sync, --warmup 0)");
        if (!o.dump_shortlist.empty() && (!o.residual_ram || o.progressive == "on"))
            throw std::invalid_argument(
                "--dump-shortlist needs the residual tier in RAM and the 8-bit rerank");
        if (!o.dump_intervals.empty() &&
            (o.progressive != "on" || o.progressive_split != 4 || !o.progressive_audit))
            throw std::invalid_argument(
                "--dump-intervals needs --progressive on --progressive-split 4 --progressive-audit");
    }
    if (o.progressive == "off" &&
        (o.progressive_audit || o.progressive_split || o.progressive_reads != "all" ||
         o.progressive_early != "auto" || o.progressive_high_query_bits != 0 || o.c_low_given))
        throw std::invalid_argument("--c-low and --progressive-audit need --progressive on");
    if ((o.arrival_qps > 0) != (o.arrival_window_s > 0))
        throw std::invalid_argument(
            "--arrival-qps and --arrival-window-s go together (the open loop)");
    if (o.arrival_qps > 0 && (o.passes != 1 || o.io == "pipeline"))
        throw std::invalid_argument(
            "the open loop runs one pass in lanes (not --passes, not --io pipeline)");
    if (o.warmup && o.warmup < o.lanes)
        throw std::invalid_argument(
            "--warmup N needs N >= --lanes: every lane runs at least one warm-up query");
    if (o.kernels == "vnni" && !leaf_kernel_given)
        o.router_leaf_kernel = "vnni";
    return o;
}

std::map<std::string, std::string> device_profile(const std::string& device,
                                                  std::string& resolved) {
    std::string name = device;
    if (name == "auto") {
        std::ifstream product("/sys/devices/virtual/dmi/id/product_name");
        std::string model;
        std::getline(product, model);
        name = model.rfind("i7i.", 0) == 0 ? "i7i" : "generic";
    }
    resolved = name;
    // AWS i7i instance store. Its drives have 4 KiB physical sectors, so reads are 4 KiB aligned
    // (reads at 512-byte offsets are slower), and only touching reads are merged (reading through
    // a gap costs more than it saves). Registered files and read buffers save the per-read file
    // lookup and page pinning; a buffer the kernel refuses to register falls back to ordinary
    // reads. NVMe passthrough is --passthrough on.
    if (name == "i7i")
        return {{"MARS_DIRECT_ALIGN", "4096"},
                {"MARS_DISK_COALESCE_GAP", "0"},
                {"MARS_URING_FLAGS", "fixed_file,fixed_buffers"}};
    // Read granularity from the file system (statx); touching reads merged.
    if (name == "generic")
        return {};
    if (access(name.c_str(), R_OK))
        throw std::invalid_argument("--device must be auto, i7i, generic or a readable file: " +
                                    name);
    return settings::read_file(name);
}

settings library_settings(const search_options& o,
                          const std::map<std::string, std::string>& profile) {
    auto s = settings::from_values(profile);
    auto add_flag = [&](const char* name) {
        const std::string flags = s.uring.flags.value_or("");
        if (flags.find(name) == std::string::npos)
            s.uring.flags =
                flags.empty() || flags == "none" ? std::string(name) : flags + "," + name;
    };
    if (o.passthrough)
        add_flag("passthrough");
    if (o.completions == "iopoll")
        add_flag("iopoll");
    s.disk.fetch_backend = o.io == "pipeline" ? "cross" : "inline";
    s.disk.stream = o.stream;
    s.disk.coalesce_reads = o.coalesce;
    s.ivf.reduce = o.reduce;
    s.ivf.regroup = o.regroup;
    s.ivf.scan_query_bits = unsigned(o.scan_query_bits);
    s.ivf.scan_query_scale = o.scan_query_scale;
    s.ivf.fill_missing =
        o.fill_missing == "on" || (o.fill_missing == "auto" && o.reduce == "partitioned" &&
                                   o.regroup == "bins16" && o.scan_query_bits != 1);
    if (o.range_docs)
        s.ivf.range_shift = unsigned(std::countr_zero(o.range_docs));
    if (o.reduce_workers != "auto")
        s.ivf.reduce_workers = std::stoul(o.reduce_workers);
    s.ivf.reduce_passes = unsigned(o.reduce_passes);
    s.ivf.reduce_state = o.reduce_state;
    s.ivf.dense_ids = o.dense_ids;
    if (o.kernels == "auto")
        s.refine.backend = s.rerank.kernel = "auto";
    else if (o.kernels == "amx")
        s.refine.backend = s.rerank.kernel = "amx";
    else if (o.kernels == "vnni")  // and the router's int8 leaves (parse_search_options)
        s.refine.backend = s.rerank.kernel = "vnni";
    else if (o.kernels == "avx512") {
        s.refine.backend = "lut";  // FastScan tables (AVX-512)
        s.rerank.kernel = "blocked";
    } else {  // scalar where a scalar kernel exists; refinement keeps its tables
        s.refine.backend = "lut";
        s.rerank.kernel = "scalar";
    }
    if (!o.refine_kernel.empty())
        s.refine.backend = o.refine_kernel;
    if (!o.rerank_kernel.empty())
        s.rerank.kernel = o.rerank_kernel;
    s.refine.query_bits = o.refine_query_bits;
    s.refine.prefetch = o.refine_prefetch;
    s.rerank.prefetch = o.rerank_prefetch;
    s.rerank.query_bits =
        o.rerank_query_bits;  // 8 needs the AMX rerank (checked by kernels::plan_kernels)
    return s;
}

std::string options_json(const search_options& o, const std::string& device) {
    auto flag = [](bool b) {
        return b ? "true" : "false";
    };
    // Members present only with some options. Their doubles print with six decimals.
    const std::string confidence =
        o.c_shortlist > 0 ? fmt::format(R"(,"c_shortlist":{confidence:.6f},"gamma":{gamma:.6f})",
                                        "confidence"_a = o.c_shortlist,
                                        "gamma"_a = o.gamma)
                          : std::string();
    const std::string router =
        o.router_leaves == "auto" && o.router_coarse == "auto"
            ? std::string()
            : fmt::format(R"(,"router_leaves":{leaves},"router_coarse":{coarse},)"
                          R"("router_leaf_kernel":{leaf_kernel})",
                          "leaves"_a = quote(o.router_leaves),
                          "coarse"_a = quote(o.router_coarse),
                          "leaf_kernel"_a = quote(o.router_leaf_kernel));
    const std::string progressive =
        o.progressive == "off"
            ? std::string()
            : fmt::format(
                  R"(,"progressive":{progressive},"top_m":{top_m},"progressive_z":{z:.6f},)"
                  R"("c_low":{confidence:.6f},"progressive_bound":"cov",)"
                  R"("progressive_split":{split},"progressive_reads":{reads},"progressive_early":{early},)"
                  R"("progressive_high_query_bits":{high_query_bits},"progressive_audit":{audit},)"
                  R"("high_plane":{high_plane},"progressive_low":{low})",
                  "progressive"_a = quote(o.progressive),
                  "top_m"_a = o.top_m,
                  "z"_a = o.progressive_z,
                  "confidence"_a = o.c_low,
                  "split"_a = o.progressive_split,
                  "reads"_a = quote(o.progressive_reads),
                  "early"_a = quote(o.progressive_early),
                  "high_query_bits"_a = o.progressive_high_query_bits,
                  "audit"_a = flag(o.progressive_audit),
                  "high_plane"_a =
                      quote(o.high_plane.empty() ? std::string(o.residual_ram ? "ram" : "ssd")
                                                 : o.high_plane),
                  "low"_a = quote(o.progressive_low));
    return fmt::format(
        R"({{"nprobe":{nprobe},"k_doc":{k_doc},"shortlist":{shortlist}{confidence},)"
        R"("k":{k},"plan":{plan},"router_probes":{router_probes},)"
        R"("router_query_bits":{router_query_bits})"
        R"({router}{progressive},"tiers":{tiers},"threads":{threads},"lanes":{lanes},)"
        R"("pipeline_depth":{pipeline_depth},)"
        R"("refine_prefetch":{refine_prefetch},)"
        R"("rerank_prefetch":{rerank_prefetch},"huge_pages":{huge_pages},)"
        R"("lane_siblings":{lane_siblings},"passes":{passes},)"
        R"("warmup":{warmup},"arrival_qps":{arrival_qps:g},"arrival_window_s":{arrival_window_s:g},)"
        R"("arrival_warmup_s":{arrival_warmup_s:g},"drain_timeout_s":{drain_timeout_s:g},)"
        R"("arrival_seed":{arrival_seed},"io":{io},"reduce":{reduce},)"
        R"("regroup":{regroup},"scan_query_bits":{scan_query_bits},)"
        R"("scan_query_scale":{scan_query_scale},"range_docs":{range_docs},)"
        R"("reduce_workers":{reduce_workers},"reduce_passes":{reduce_passes},)"
        R"("reduce_state":{reduce_state},)"
        R"("dense_ids":{dense_ids},"pmu_events":{pmu_events},)"
        R"("kernels":{kernels},"amx_schedule":{amx_schedule},)"
        R"("refine_kernel":{refine_kernel},"rerank_kernel":{rerank_kernel},)"
        R"("refine_query_bits":{refine_query_bits},"rerank_query_bits":{rerank_query_bits},)"
        R"("stream":{stream},"coalesce":{coalesce},"page_mates":{page_mates},)"
        R"("passthrough":{passthrough},"completions":{completions},)"
        R"("device":{device}}})",
        "nprobe"_a = o.nprobe,
        "k_doc"_a = o.k_doc,
        "shortlist"_a = o.shortlist,
        "confidence"_a = confidence,
        "k"_a = o.k,
        "plan"_a = quote(o.plan),
        "router_probes"_a = o.router_probes == "auto" ? quote(o.router_probes) : o.router_probes,
        "router_query_bits"_a = o.router_query_bits,
        "router"_a = router,
        "progressive"_a = progressive,
        "tiers"_a = quote(o.tiers()),
        "threads"_a = o.threads,
        "lanes"_a = o.lanes,
        "pipeline_depth"_a = o.pipeline_depth,
        "refine_prefetch"_a = o.refine_prefetch,
        "rerank_prefetch"_a = o.rerank_prefetch,
        "huge_pages"_a = flag(o.huge_pages),
        "lane_siblings"_a = flag(o.lane_siblings),
        "passes"_a = o.passes,
        "warmup"_a = o.warmup,
        "arrival_qps"_a = o.arrival_qps,
        "arrival_window_s"_a = o.arrival_window_s,
        "arrival_warmup_s"_a = o.arrival_warmup_s,
        "drain_timeout_s"_a = o.drain_timeout_s,
        "arrival_seed"_a = o.arrival_seed,
        "io"_a = quote(o.io),
        "reduce"_a = quote(o.reduce),
        "regroup"_a = quote(o.regroup),
        "scan_query_bits"_a = o.scan_query_bits,
        "scan_query_scale"_a = quote(o.scan_query_scale),
        "range_docs"_a = o.range_docs ? o.range_docs : 65536,
        "reduce_workers"_a = quote(o.reduce_workers),
        "reduce_passes"_a = o.reduce_passes,
        "reduce_state"_a = quote(o.reduce_state),
        "dense_ids"_a = quote(o.dense_ids),
        "pmu_events"_a = quote(o.pmu_events),
        "kernels"_a = quote(o.kernels),
        "amx_schedule"_a = quote(o.amx_schedule),
        "refine_kernel"_a = quote(o.refine_kernel),
        "rerank_kernel"_a = quote(o.rerank_kernel),
        "refine_query_bits"_a = o.refine_query_bits,
        "rerank_query_bits"_a = o.rerank_query_bits,
        "stream"_a = flag(o.stream),
        "coalesce"_a = flag(o.coalesce),
        "page_mates"_a = flag(o.page_mates),
        "passthrough"_a = flag(o.passthrough),
        "completions"_a = quote(o.completions),
        "device"_a = quote(device));
}
}  // namespace mars::app
