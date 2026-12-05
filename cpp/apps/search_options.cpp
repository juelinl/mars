// mars_search's option parsing (apps/search_options.hpp): the --help text, the flags and their
// checks, device profiles, and the engine configuration a run loads with.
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
    unsigned long long value = 0;
    try {
        value = std::stoull(text, &used);
    } catch (...) {
        used = 0;
    }
    if (text.empty() || text[0] == '-' || used != text.size() || (!value && !zero_ok) ||
        value > size_t(std::numeric_limits<int>::max()))
        throw std::invalid_argument(flag + " needs a " + (zero_ok ? "nonnegative" : "positive") +
                                    " integer, got " + text);
    return size_t(value);
}

// `text` if it is one of `allowed`, else throws naming them.
std::string choice(const std::string& flag,
                   const std::string& text,
                   std::initializer_list<const char*> allowed) {
    std::string list;
    for (const char* option : allowed) {
        if (text == option)
            return text;
        list += (list.empty() ? "" : "|") + std::string(option);
    }
    throw std::invalid_argument(flag + " must be " + list + ", got " + text);
}

std::string quote(const std::string& text) {
    std::string out = "\"";
    for (char character : text) {
        if (character == '"' || character == '\\')
            out += '\\';
        out += character;
    }
    return out + "\"";
}
}  // namespace

const char* search_usage() {
    return R"(Usage: mars_search BUNDLE QUERIES [options]

Search (the knobs that trade recall for speed)
  --k N               results per query (100)
  --nprobe N          n_probe: IVF leaves probed per query token (96)
  --k-doc N           K_doc: candidates kept after the IVF scan for document-level
                      filtering (1800)
  --c-shortlist C     C_shortlist, the adaptive shortlist's confidence: each query
                      reranks the candidates whose one-bit score could, with
                      probability C, still reach its top k; C in (0.5, 1), e.g.
                      0.95, 0.975, 0.99 (0.975)
  --plan FILE         several settings, one per line: "ID N_PROBE K_DOC
                      [C_SHORTLIST]"; each runs over every query in turn
  --target T          the setting mars_tune found fastest for Recall@k >= T
                      (BUNDLE/tuning.json, for these --tiers and --k); instead of
                      --nprobe, --k-doc, --c-shortlist and --plan
Placement
  --tiers I,F,R       where the IVF, flat and residual tiers live: ram or ssd each
                      (ram,ssd,ssd); ram,ram,ram all in DRAM, ram,ram,ssd the
                      hybrid, ssd,ssd,ssd all on SSD
Execution
  --threads N         worker threads (default: every allowed CPU)
  --lanes N           queries in flight (1); each gets threads / lanes threads
  --kernels auto|amx|vnni|avx512|scalar
                      scoring kernels (auto: the best this CPU has; AMX and VNNI
                      return the same documents)
  --device auto|i7i|generic|FILE
                      read granularity, coalescing gap and io_uring flags (auto:
                      i7i on an AWS i7i instance, else generic); FILE holds MARS_*
                      KEY=VALUE lines (e.g. MARS_DIRECT_ALIGN=4096)
Measurement
  --queries N         run N queries (default: all) starting at --first Q (0)
  --query-ids FILE    run these query ids instead
  --passes N          repeat the run (1)
  --warmup N          before the first pass, run the first N queries at the first
                      setting unmeasured: keeps a fresh process's start-up cost out
                      of the numbers (0; at least --lanes, e.g. 500 at 96 lanes)
  --arrival-qps X     open loop: Poisson arrivals at X queries/s (with
                      --arrival-window-s), run in --lanes lanes; a query's latency
                      counts from its arrival
  --arrival-window-s W  the measurement window: one arrival schedule over
                      --arrival-warmup-s (0) + W seconds, cycling through the
                      queries; rows mark the arrivals inside the window
  --arrival-warmup-s S  arrivals before the window (0)
  --drain-timeout-s D after the window, run what has arrived for at most D
                      seconds (60); the rest is reported censored
  --arrival-seed N    the arrival schedule's seed (1)
Output (one JSON row per query on stdout)
  --trace             also print each query's shortlist
  --profile           detailed stage timing
  --print-config      print the effective configuration and exit)";
}

search_options parse_search_options(int argc, char** argv) {
    search_options options;
    std::vector<std::string> positional;
    std::string knobs;  // the last of --nprobe, --k-doc, --c-shortlist, --plan given
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i], value;
        if (arg == "-h" || arg == "--help")
            throw std::invalid_argument("help");
        if (arg.rfind("--", 0) != 0) {
            positional.push_back(arg);
            continue;
        }
        const auto equals = arg.find('=');
        bool has_value = equals != std::string::npos;
        if (has_value) {
            value = arg.substr(equals + 1);
            arg.resize(equals);
        }
        auto flag = [&](const char* name) {
            return arg == name;
        };
        // Flags without a value.
        if (flag("--trace") || flag("--profile") || flag("--print-config")) {
            if (has_value)
                throw std::invalid_argument(arg + " takes no value");
            (flag("--trace")     ? options.trace
             : flag("--profile") ? options.profile
                                 : options.print_config) = true;
            continue;
        }
        if (!has_value) {
            if (i + 1 >= argc)
                throw std::invalid_argument(arg + " needs a value");
            value = argv[++i];
        }
        if (flag("--nprobe") || flag("--k-doc") || flag("--plan") || flag("--c-shortlist"))
            knobs = arg;
        if (flag("--nprobe"))
            options.nprobe = positive(arg, value);
        else if (flag("--k-doc"))
            options.k_doc = positive(arg, value);
        else if (flag("--k"))
            options.k = positive(arg, value);
        else if (flag("--plan"))
            options.plan = value;
        else if (flag("--target")) {
            size_t used = 0;
            try {
                options.target = std::stod(value, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (used != value.size() || !(options.target > 0 && options.target <= 1))
                throw std::invalid_argument("--target must be in (0, 1]");
        } else if (flag("--queries"))
            options.count = positive(arg, value);
        else if (flag("--first"))
            options.first = positive(arg, value, true);
        else if (flag("--query-ids"))
            options.query_ids = value;
        else if (flag("--tiers")) {
            std::vector<std::string> parts;
            std::stringstream in(value);
            for (std::string part; std::getline(in, part, ',');)
                parts.push_back(choice(arg, part, {"ram", "ssd"}));
            if (parts.size() != 3)
                throw std::invalid_argument("--tiers needs three values (IVF,FLAT,RESIDUAL)");
            options.ivf_ram = parts[0] == "ram";
            options.flat_ram = parts[1] == "ram";
            options.residual_ram = parts[2] == "ram";
        } else if (flag("--c-shortlist")) {
            size_t used = 0;
            try {
                options.c_shortlist = std::stod(value, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (used != value.size() || !(options.c_shortlist > 0.5 && options.c_shortlist < 1))
                throw std::invalid_argument("--c-shortlist must be in (0.5, 1)");
        } else if (flag("--threads"))
            options.threads = positive(arg, value);
        else if (flag("--lanes"))
            options.lanes = positive(arg, value);
        else if (flag("--passes"))
            options.passes = positive(arg, value);
        else if (flag("--warmup"))
            options.warmup = std::stoul(value);
        else if (flag("--arrival-qps") || flag("--arrival-window-s") ||
                 flag("--arrival-warmup-s") || flag("--drain-timeout-s")) {
            size_t used = 0;
            double number = 0;
            try {
                number = std::stod(value, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            const bool zero_ok = flag("--arrival-warmup-s");
            if (used != value.size() || !std::isfinite(number) || number < 0 ||
                (number == 0 && !zero_ok))
                throw std::invalid_argument(
                    arg + (zero_ok ? " needs a number >= 0" : " needs a positive number"));
            (flag("--arrival-qps")        ? options.arrival_qps
             : flag("--arrival-window-s") ? options.arrival_window_s
             : flag("--arrival-warmup-s") ? options.arrival_warmup_s
                                          : options.drain_timeout_s) = number;
        } else if (flag("--arrival-seed"))
            options.arrival_seed = positive(arg, value);
        else if (flag("--kernels"))
            options.kernels = choice(arg, value, {"auto", "amx", "vnni", "avx512", "scalar"});
        else if (flag("--device"))
            options.device = value;
        else
            throw std::invalid_argument("unknown option " + arg + " (--help lists them)");
    }
    if (options.print_config && positional.empty())
        return options;
    if (positional.size() != 2)
        throw std::invalid_argument("expected BUNDLE QUERIES (--help for usage)");
    options.bundle = positional[0];
    options.queries = positional[1];
    if (options.k > options.k_doc)
        throw std::invalid_argument("needs K <= K_DOC");
    if (!options.query_ids.empty() && options.first)
        throw std::invalid_argument("--query-ids and --first exclude each other");
    if (options.target > 0 && !knobs.empty())
        throw std::invalid_argument("--target picks the tuned setting: not with " + knobs);
    if ((options.arrival_qps > 0) != (options.arrival_window_s > 0))
        throw std::invalid_argument(
            "--arrival-qps and --arrival-window-s go together (the open loop)");
    if (options.arrival_qps > 0 && options.passes != 1)
        throw std::invalid_argument(
            "the open loop runs one pass in lanes (not --passes, not --io pipeline)");
    if (options.warmup && options.warmup < options.lanes)
        throw std::invalid_argument(
            "--warmup N needs N >= --lanes: every lane runs at least one warm-up query");
    return options;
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
    // reads.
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
    return device_settings::read_file(name);
}

search::engine_config engine_config_of(const search_options& options,
                                       const std::map<std::string, std::string>& profile) {
    using search::placement;
    search::engine_config c;
    c.ivf = options.ivf_ram ? placement::kDram : placement::kSsd;
    c.flat = options.flat_ram ? placement::kDram : placement::kSsd;
    c.residual = options.residual_ram ? placement::kDram : placement::kSsd;
    c.device = device_settings::from_values(profile);
    c.profile = options.profile;
    if (options.kernels == "auto")
        c.kernels = {"auto", "auto"};
    else if (options.kernels == "amx")
        c.kernels = {"amx", "amx"};
    else if (options.kernels == "vnni") {
        c.kernels = {"vnni", "vnni"};
        c.router_leaf_kernel = kernels::leaf_int8::kernel::kVnni;  // the router's int8 leaves too
    } else if (options.kernels == "avx512")
        c.kernels = {"lut", "blocked"};  // FastScan tables, float rerank (AVX-512)
    else  // scalar where a scalar kernel exists; refinement keeps its tables
        c.kernels = {"lut", "scalar"};
    return c;
}

std::string options_json(const search_options& options, const std::string& device) {
    // Members present only with some options. Their doubles print with six decimals.
    const std::string confidence =
        options.c_shortlist > 0
            ? fmt::format(R"(,"c_shortlist":{confidence:.6f},"gamma":{gamma:.6f},)"
                          R"("gamma_source":{source})",
                          "confidence"_a = options.c_shortlist,
                          "gamma"_a = options.gamma,
                          "source"_a = quote(options.gamma_source))
            : std::string();
    const std::string target =
        options.target > 0 ? fmt::format(R"(,"target":{target:g})", "target"_a = options.target)
                           : "";
    return fmt::format(
        R"({{"nprobe":{nprobe},"k_doc":{k_doc}{confidence}{target},)"
        R"("k":{k},"plan":{plan},"tiers":{tiers},"threads":{threads},"lanes":{lanes},)"
        R"("passes":{passes},)"
        R"("warmup":{warmup},"arrival_qps":{arrival_qps:g},"arrival_window_s":{arrival_window_s:g},)"
        R"("arrival_warmup_s":{arrival_warmup_s:g},"drain_timeout_s":{drain_timeout_s:g},)"
        R"("arrival_seed":{arrival_seed},)"
        R"("kernels":{kernels},)"
        R"("device":{device}}})",
        "nprobe"_a = options.nprobe,
        "k_doc"_a = options.k_doc,
        "confidence"_a = confidence,
        "target"_a = target,
        "k"_a = options.k,
        "plan"_a = quote(options.plan),
        "tiers"_a = quote(options.tiers()),
        "threads"_a = options.threads,
        "lanes"_a = options.lanes,
        "passes"_a = options.passes,
        "warmup"_a = options.warmup,
        "arrival_qps"_a = options.arrival_qps,
        "arrival_window_s"_a = options.arrival_window_s,
        "arrival_warmup_s"_a = options.arrival_warmup_s,
        "drain_timeout_s"_a = options.drain_timeout_s,
        "arrival_seed"_a = options.arrival_seed,
        "kernels"_a = quote(options.kernels),
        "device"_a = quote(device));
}
}  // namespace mars::app
