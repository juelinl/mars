// mars_search: multi-vector search over a bundle. Loads it through search::searcher with each
// tier in DRAM or on SSD, runs the queries one at a time or in lanes, and prints one JSON row per
// query plus per-pass summary lines ([RUN], [URING],
// [DISK]). Options: apps/search_options.hpp (mars_search --help).
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <sys/resource.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include "config/settings.hpp"
#include "core/io.hpp"
#include "core/print.hpp"
#include "engine.hpp"
#include "io/bulk_read.hpp"
#include "io/fetch.hpp"
#include "io/uring_reader.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/query_tokens.hpp"
#include "search/schedule/schedule.hpp"
#include "search/searcher.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/progressive.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "search/stages/routing/centroid_router.hpp"
#include "search/tuning.hpp"
#include "search_options.hpp"
#include "storage/bundle.hpp"
#include "trace/trace.hpp"

using namespace fmt::literals;

namespace mars::app {

namespace {

// Bytes this process has read from storage so far (/proc/self/io).
uint64_t process_read_bytes() {
    std::ifstream in("/proc/self/io");
    std::string key;
    uint64_t value;
    while (in >> key >> value)
        if (key == "read_bytes:")
            return value;
    throw std::runtime_error("cannot read process I/O counters");
}

// User plus system CPU time, in ms.
double cpu_ms(const rusage& usage) {
    return 1000.0 * (usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) +
           (usage.ru_utime.tv_usec + usage.ru_stime.tv_usec) / 1000.0;
}

size_t positive(const std::string& text, const char* what) {
    size_t used = 0;
    unsigned long long value = 0;
    try {
        value = std::stoull(text, &used);
    } catch (...) {
        used = 0;
    }
    if (text.empty() || text[0] == '-' || used != text.size() || !value)
        throw std::invalid_argument(std::string(what) + " must be a positive integer, got " + text);
    return size_t(value);
}

// BUNDLE/tuning.json (mars_tune): its fitted gamma and, with --target, the tuned setting for the
// run's tiers, k and query length (with the gamma it was tuned with). Without the file: gamma
// 0.23.
void apply_tuning(search_options& options, size_t query_tokens) {
    const auto path = search::tuning_path(options.bundle);
    const auto file = search::read_tuning(path);
    if (options.target > 0) {
        const auto* entry = search::find_entry(file, options.tiers(), options.k, query_tokens);
        if (!entry)
            throw std::invalid_argument(fmt::format(
                "--target: {path} has no tuning for tiers {tiers}, k {k} and {tokens}-token "
                "queries (run mars_tune)",
                "path"_a = path,
                "tiers"_a = options.tiers(),
                "k"_a = options.k,
                "tokens"_a = query_tokens));
        const auto& tuned = search::pick_setting(*entry, options.target);
        options.nprobe = tuned.nprobe;
        options.k_doc = tuned.k_doc;
        options.c_shortlist = tuned.c_shortlist;
        options.gamma = entry->gamma;
        options.gamma_source = "tuning.json";
        mars::print_tagged(
            "TUNED",
            "target={target:g} setting=t{tuned:g} nprobe={nprobe} k_doc={k_doc} "
            "c_shortlist={c:g} gamma={gamma:g} train_recall={recall:.4f} train_qps={qps:.1f} "
            "(tuned with {threads} threads in {lanes} lanes)",
            "target"_a = options.target,
            "tuned"_a = tuned.target,
            "nprobe"_a = tuned.nprobe,
            "k_doc"_a = tuned.k_doc,
            "c"_a = tuned.c_shortlist,
            "gamma"_a = entry->gamma,
            "recall"_a = tuned.recall,
            "qps"_a = tuned.qps,
            "threads"_a = entry->threads,
            "lanes"_a = entry->lanes);
    } else if (file.gamma > 0) {
        options.gamma = file.gamma;
        options.gamma_source = "tuning.json";
    }
}

// One search setting of the run: a --plan row, or the options' own (or --target's tuned setting).
// shortlist: the fixed shortlist size, used only without C_shortlist.
// c_low: reranking's fixed confidence (search::query_settings).
struct search_setting {
    std::string id;
    size_t probe, k_doc, shortlist;
    double c_shortlist;  // the adaptive shortlist's confidence
    double c_low;
};

// The run's settings (n_probe, K_doc, C_shortlist): one from the options, or the rows of --plan,
// "ID N_PROBE K_DOC [C_SHORTLIST]" with the options' C_shortlist when the fourth column is absent.
std::vector<search_setting> make_search_settings(const search_options& options) {
    const mars::search::query_settings defaults;
    auto window = [&](size_t k_doc) {
        return std::min<size_t>(size_t(defaults.shortlist), k_doc);
    };
    if (options.plan.empty())
        return {{options.target > 0 ? fmt::format("t{:g}", options.target) : "default",
                 options.nprobe,
                 options.k_doc,
                 window(options.k_doc),
                 options.c_shortlist,
                 defaults.c_low}};
    std::ifstream in(options.plan);
    if (!in)
        throw std::runtime_error("cannot open search plan " + options.plan);
    std::vector<search_setting> settings;
    std::string line;
    std::set<std::string> names;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream row(line);
        std::string id, np, cc, ss, extra;
        if (!(row >> id >> np >> cc) || (row >> ss && row >> extra))
            throw std::invalid_argument("search plan rows are ID N_PROBE K_DOC [C_SHORTLIST]");
        if (id.find_first_not_of(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") !=
                std::string::npos ||
            !names.insert(id).second)
            throw std::invalid_argument("invalid or duplicate search plan ID");
        search_setting entry{id,
                             positive(np, "N_PROBE"),
                             positive(cc, "K_DOC"),
                             0,
                             options.c_shortlist,
                             defaults.c_low};
        entry.shortlist = window(entry.k_doc);
        if (!ss.empty()) {
            size_t used = 0;
            try {
                entry.c_shortlist = std::stod(ss, &used);
            } catch (...) {
                used = 0;
            }
            if (used != ss.size() || !(entry.c_shortlist > 0.5 && entry.c_shortlist < 1))
                throw std::invalid_argument("search plan C_SHORTLIST must be in (0.5, 1), got " +
                                            ss);
        }
        if (options.k > entry.k_doc)
            throw std::invalid_argument("search plan requires K <= K_DOC");
        settings.push_back(entry);
    }
    if (settings.empty())
        throw std::invalid_argument("empty search plan");
    return settings;
}

// The request's settings for one setting of the run.
mars::search::query_settings params_of(const search_options& options,
                                       const search_setting& chosen) {
    mars::search::query_settings settings;
    settings.k = options.k;
    settings.nprobe = chosen.probe;
    settings.k_doc = chosen.k_doc;
    settings.shortlist = chosen.shortlist;
    settings.c_shortlist = chosen.c_shortlist;
    settings.gamma = options.gamma;
    settings.c_low = chosen.c_low;
    return settings;
}

// Query ids: --query-ids, else first .. first + count.
std::vector<size_t> select_queries(const search_options& options, size_t num_queries) {
    std::vector<size_t> ids;
    if (!options.query_ids.empty()) {
        std::ifstream in(options.query_ids);
        if (!in)
            throw std::runtime_error("cannot open query ids " + options.query_ids);
        std::string word;
        std::set<size_t> seen;
        while (in >> word) {
            size_t id = word == "0" ? 0 : positive(word, "query id");
            if (id >= num_queries || !seen.insert(id).second)
                throw std::invalid_argument("invalid or duplicate query id");
            ids.push_back(id);
        }
        if (ids.empty())
            throw std::invalid_argument("empty query id file");
    } else {
        if (options.first >= num_queries)
            throw std::invalid_argument("--first outside the query file");
        ids.resize(num_queries - options.first);
        std::iota(ids.begin(), ids.end(), options.first);
    }
    if (options.count && options.count < ids.size())
        ids.resize(options.count);
    return ids;
}

// Appends ,"NAME":[id,...] to a JSON row.
void write_ids(std::string& out, const char* name, const std::vector<size_t>& ids) {
    fmt::format_to(std::back_inserter(out),
                   R"(,"{name}":[{ids}])",
                   "name"_a = name,
                   "ids"_a = fmt::join(ids, ","));
}

// Everything a driver needs for one search setting.
struct run_context {
    const search_options& options;
    const engine& eng;
    const std::vector<float>& queries;
    const std::vector<size_t>& query_ids;
    const mars::search::query_settings& runtime;
    const search_setting& setting;
    size_t tokens, dim;
};

mars::search::request request_of(const run_context& ctx) {
    return ctx.eng.request(ctx.runtime);
}

mars::search::batch batch_of(const run_context& ctx) {
    mars::search::batch batch;
    batch.queries = ctx.queries.data();
    batch.tokens = ctx.tokens;
    batch.dim = ctx.dim;
    batch.rows = ctx.query_ids;
    return batch;
}

// The fields every query row starts with.
void write_row_head(
    std::string& out, const run_context& ctx, size_t query, size_t pass, const char* mode) {
    const auto& runtime = ctx.runtime;
    fmt::format_to(
        std::back_inserter(out),
        R"({{"query":{query},"pass":{pass},"mode":"{mode}","config":"{config}",)"
        R"("nprobe":{nprobe},"k_doc":{k_doc},)"
        R"("shortlist_cap":{shortlist_cap},"c_shortlist":{c_shortlist:g},"c_low":{c_low:g},)"
        R"("tiers":"{tiers}","io":"{io}","threads":{threads},"lanes":{lanes})",
        "query"_a = ctx.query_ids[query],
        "pass"_a = pass,
        "mode"_a = mode,
        "config"_a = ctx.setting.id,
        "nprobe"_a = runtime.nprobe,
        "k_doc"_a = runtime.k_doc,
        "shortlist_cap"_a = runtime.shortlist,
        "c_shortlist"_a = runtime.c_shortlist,
        "c_low"_a = runtime.c_low,
        "tiers"_a = ctx.options.tiers(),
        "io"_a = ctx.eng.io(),
        "threads"_a = ctx.eng.threads(),
        "lanes"_a = ctx.options.lanes);
}

void write_row_tail(std::string& out, const run_context& ctx, const mars::search::result& result) {
    mars::trace::write_json_fields(out, result.trace);
    write_ids(out, "ids", result.ids);
    if (ctx.options.trace)
        write_ids(out, "shortlist_ids", result.trace.shortlist_ids);
}

// The io_uring counters at the end of the last pass (or of the warm-up).
mars::io::uring_reader::process_counters uring_last;

// Prints [URING], the io_uring reads of the pass just finished: reads submitted, as NVMe
// passthrough commands and as their fallbacks; the most one ring held at once (process peak) and
// the deepest ring; reads into registered buffers and their fallbacks. iou_wrk counts the
// kernel's io-wq worker threads alive now, which run the requests the kernel could not issue
// inline (e.g. with no free device tag). sq_threads counts the shared SQPOLL kernel threads.

void print_uring_pass(size_t pass) {
    auto& last = uring_last;
    const auto now = mars::io::uring_reader::process_totals();
    size_t iou_wrk = 0;
    std::error_code ec;
    for (const auto& task : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        std::ifstream comm(task.path() / "comm");
        std::string name;
        if (std::getline(comm, name) && name.rfind("iou-wrk", 0) == 0)
            ++iou_wrk;
    }
    mars::print_tagged(
        "URING",
        "pass={pass} submitted={submitted} passthrough={passthrough} fallbacks={fallbacks} "
        "peak_in_flight={peak_in_flight} rings={rings} deepest_ring={deepest_ring} fixed={fixed} "
        "fixed_fallbacks={fixed_fallbacks} registrations={registrations} iou_wrk={iou_wrk} "
        "sq_threads={sq_threads}",
        "pass"_a = pass,
        "submitted"_a = now.submitted - last.submitted,
        "passthrough"_a = now.passthrough_reads - last.passthrough_reads,
        "fallbacks"_a = now.passthrough_fallbacks - last.passthrough_fallbacks,
        "peak_in_flight"_a = now.peak_requests,
        "rings"_a = now.rings,
        "deepest_ring"_a = now.deepest_ring,
        "fixed"_a = now.fixed_reads - last.fixed_reads,
        "fixed_fallbacks"_a = now.fixed_fallbacks - last.fixed_fallbacks,
        "registrations"_a = now.fixed_registrations - last.fixed_registrations,
        "iou_wrk"_a = iou_wrk,
        "sq_threads"_a = mars::io::uring_reader::shared_sq_threads());
    last = now;
}

// Device reads (/proc/diskstats) of the NVMe namespaces without partitions, i.e. the data drives
// and not a partitioned boot volume: reads completed and 512-byte sectors read, per drive.
std::map<std::string, std::pair<uint64_t, uint64_t>> disk_reads() {
    std::map<std::string, std::pair<uint64_t, uint64_t>> all, out;
    std::set<std::string> partitioned;
    std::ifstream in("/proc/diskstats");
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream f(line);
        unsigned major = 0, minor = 0;
        std::string name;
        uint64_t reads = 0, merged = 0, sectors = 0;
        if (!(f >> major >> minor >> name >> reads >> merged >> sectors))
            continue;
        if (name.rfind("nvme", 0) != 0)
            continue;
        if (const auto position = name.rfind('p');
            position != std::string::npos && name.find('n', 4) < position) {
            partitioned.insert(name.substr(0, position));  // nvmeXnYpZ: a partition of nvmeXnY
            continue;
        }
        all[name] = {reads, sectors};
    }
    for (const auto& [name, v] : all)
        if (!partitioned.count(name))
            out[name] = v;
    return out;
}

// Prints [DISK], what the drives served during a pass: GB/s (decimal), read requests per second
// (after the block layer merges them), 4 KiB pages per second (the unit SSD reads cost), the
// mean request size, and the slowest and fastest drive's GB/s.
void print_disk_pass(size_t pass,
                     const std::string& setting,
                     const std::map<std::string, std::pair<uint64_t, uint64_t>>& before,
                     double wall_ms) {
    const auto after = disk_reads();
    const double s = wall_ms / 1e3;
    uint64_t reads = 0, bytes = 0;
    double lo = 0, hi = 0;
    bool first = true;
    for (const auto& [name, v] : after) {
        const auto it = before.find(name);
        if (it == before.end())
            continue;
        const uint64_t r = v.first - it->second.first, b = (v.second - it->second.second) * 512;
        reads += r;
        bytes += b;
        const double gbps = s > 0 ? double(b) / 1e9 / s : 0;
        lo = first ? gbps : std::min(lo, gbps);
        hi = first ? gbps : std::max(hi, gbps);
        first = false;
    }
    mars::print_tagged("DISK",
                       "pass={pass} setting={setting} drives={drives} read_gb={read_gb:g} "
                       "gbps={gbps:g} iops={iops:g} pages4k_per_s={pages4k_per_s:g} "
                       "request_kib={request_kib:g} drive_gbps_min={drive_gbps_min:g} "
                       "drive_gbps_max={drive_gbps_max:g}",
                       "pass"_a = pass,
                       "setting"_a = setting,
                       "drives"_a = after.size(),
                       "read_gb"_a = double(bytes) / 1e9,
                       "gbps"_a = s > 0 ? double(bytes) / 1e9 / s : 0,
                       "iops"_a = s > 0 ? double(reads) / s : 0,
                       "pages4k_per_s"_a = s > 0 ? double(bytes) / 4096 / s : 0,
                       "request_kib"_a = reads ? double(bytes) / 1024 / double(reads) : 0,
                       "drive_gbps_min"_a = lo,
                       "drive_gbps_max"_a = hi);
}

// Runs the queries in lanes (several in flight, each on its own team) or in pipelines, and prints
// the pass lines and one row per query.
void run_concurrent(const run_context& ctx) {
    const auto& options = ctx.options;
    const auto request = request_of(ctx);
    const auto batch = batch_of(ctx);
    const char* mode = "lanes";
    for (size_t pass = 0; pass < options.passes; ++pass) {
        const auto lanes = ctx.eng.lane_options();
        const auto disks = disk_reads();
        const auto pass_result = mars::search::lanes(request, batch, lanes);
        mars::print_tagged("RUN",
                           "mode={mode} pass={pass} queries={queries} lanes={lanes} "
                           "wall_ms={wall_ms:g} qps={qps:g} arrival_qps=0",
                           "mode"_a = mode,
                           "pass"_a = pass,
                           "queries"_a = ctx.query_ids.size(),
                           "lanes"_a = options.lanes,
                           "wall_ms"_a = pass_result.wall_ms,
                           "qps"_a = pass_result.qps());
        print_uring_pass(pass);
        print_disk_pass(pass, ctx.setting.id, disks, pass_result.wall_ms);
        for (size_t query = 0; query < ctx.query_ids.size(); ++query) {
            const auto& result = pass_result.queries[query];
            std::string row;
            write_row_head(row, ctx, query, pass, mode);
            fmt::format_to(std::back_inserter(row),
                           R"(,"lane":{lane},"start_ms":{start_ms:g},"arrival_ms":0,)"
                           R"("latency_ms":{latency_ms:g},"pass_wall_ms":{pass_wall_ms:g},)"
                           R"("pass_qps":{pass_qps:g},"ms":{ms:g})",
                           "lane"_a = result.lane,
                           "start_ms"_a = result.start_ms,
                           "latency_ms"_a = result.latency_ms,
                           "pass_wall_ms"_a = pass_result.wall_ms,
                           "pass_qps"_a = pass_result.qps(),
                           "ms"_a = result.ms);
            write_row_tail(row, ctx, result);
            mars::print_line("{row}}}", "row"_a = row);
        }
    }
}

// The open loop (--arrival-qps with --arrival-window-s): one seeded Poisson schedule over the
// warm-up and the measurement window, cycling through the queries, run in lanes (a query starts no
// earlier than its arrival), then a bounded drain (--drain-timeout-s). One row per arrival: seq
// (arrival order), arrival / start / latency (from the arrival), in_window (arrival inside the
// window) and censored (not started by the drain deadline: no latency, no results).
void run_continuous(const run_context& ctx) {
    const auto& options = ctx.options;
    const double warm_ms = options.arrival_warmup_s * 1000,
                 end_ms = warm_ms + options.arrival_window_s * 1000;
    const auto arrivals =
        mars::search::continuous_arrivals(options.arrival_qps, end_ms, options.arrival_seed);
    std::vector<size_t> rows(arrivals.size());
    for (size_t i = 0; i < rows.size(); ++i)
        rows[i] = ctx.query_ids[i % ctx.query_ids.size()];
    const run_context view{
        ctx.options, ctx.eng, ctx.queries, rows, ctx.runtime, ctx.setting, ctx.tokens, ctx.dim};
    auto lanes = ctx.eng.lane_options();
    lanes.arrivals = &arrivals;
    lanes.drain_deadline_ms = end_ms + options.drain_timeout_s * 1000;
    const auto disks = disk_reads();
    const auto pass_result = mars::search::lanes(request_of(view), batch_of(view), lanes);
    size_t in_window = 0, censored = 0, in_window_censored = 0;
    for (size_t query = 0; query < rows.size(); ++query) {
        const bool w = arrivals[query] >= warm_ms;
        in_window += w;
        censored += pass_result.queries[query].censored;
        in_window_censored += w && pass_result.queries[query].censored;
    }
    mars::print_tagged("RUN",
                       "mode=continuous pass=0 queries={queries} lanes={lanes} wall_ms={wall_ms:g} "
                       "qps={qps:g} arrival_qps={arrival_qps:g} warmup_ms={warmup_ms:g} "
                       "window_end_ms={window_end_ms:g} in_window={in_window} censored={censored} "
                       "in_window_censored={in_window_censored}",
                       "queries"_a = rows.size(),
                       "lanes"_a = options.lanes,
                       "wall_ms"_a = pass_result.wall_ms,
                       "qps"_a = pass_result.qps(),
                       "arrival_qps"_a = options.arrival_qps,
                       "warmup_ms"_a = warm_ms,
                       "window_end_ms"_a = end_ms,
                       "in_window"_a = in_window,
                       "censored"_a = censored,
                       "in_window_censored"_a = in_window_censored);
    print_uring_pass(0);
    print_disk_pass(0, ctx.setting.id, disks, pass_result.wall_ms);
    for (size_t query = 0; query < rows.size(); ++query) {
        const auto& result = pass_result.queries[query];
        std::string row;
        write_row_head(row, view, query, 0, "continuous");
        fmt::format_to(
            std::back_inserter(row),
            R"(,"seq":{seq},"lane":{lane},"start_ms":{start_ms:g},"arrival_ms":{arrival_ms:g},)"
            R"("latency_ms":{latency_ms:g},"in_window":{in_window},"censored":{censored},)"
            R"("pass_wall_ms":{pass_wall_ms:g},"ms":{ms:g})",
            "seq"_a = query,
            "lane"_a = result.lane,
            "start_ms"_a = result.start_ms,
            "arrival_ms"_a = result.arrival_ms,
            "latency_ms"_a = result.latency_ms,
            "in_window"_a = arrivals[query] >= warm_ms ? "true" : "false",
            "censored"_a = result.censored ? "true" : "false",
            "pass_wall_ms"_a = pass_result.wall_ms,
            "ms"_a = result.ms);
        if (!result.censored)
            write_row_tail(row, view, result);
        mars::print_line("{row}}}", "row"_a = row);
    }
}

// Runs the queries one at a time, with process-wide counters (read bytes, CPU time, context
// switches, memory) per query in its row.
void run_sequential(const run_context& ctx) {
    const auto& options = ctx.options;
    for (size_t pass = 0; pass < options.passes; ++pass) {
        auto around = [&](size_t query,
                          const std::function<const mars::search::result&()>& search) {
            const auto read_before = process_read_bytes();
            rusage before{}, after{};
            getrusage(RUSAGE_SELF, &before);
            const auto& result = search();
            getrusage(RUSAGE_SELF, &after);
            const auto read_bytes = process_read_bytes() - read_before;
            std::string row;
            write_row_head(row, ctx, query, pass, "sequential");
            fmt::format_to(std::back_inserter(row),
                           R"(,"routing":"batched",)"
                           R"("ms":{ms:g},"cpu_ms":{cpu_ms:g},"residual_bits":{residual_bits},)"
                           R"("voluntary_csw":{voluntary_csw},"involuntary_csw":{involuntary_csw},)"
                           R"("process_read_bytes":{process_read_bytes},)"
                           R"("peak_rss_kib":{peak_rss_kib},"rss_kib":{rss_kib})",
                           "ms"_a = result.ms,
                           "cpu_ms"_a = cpu_ms(after) - cpu_ms(before),
                           "residual_bits"_a = ctx.eng.searcher().residual().residual_bits(),
                           "voluntary_csw"_a = after.ru_nvcsw - before.ru_nvcsw,
                           "involuntary_csw"_a = after.ru_nivcsw - before.ru_nivcsw,
                           "process_read_bytes"_a = read_bytes,
                           "peak_rss_kib"_a = after.ru_maxrss,
                           "rss_kib"_a = current_rss_kib());
            {
                const auto& route_profile =
                    mars::search::centroid_router::last_profile();  // this thread's last route
                fmt::format_to(
                    std::back_inserter(row),
                    R"(,"router_prepare_ms":{prepare_ms:g},)"
                    R"("router_coarse_ms":{coarse_ms:g},)"
                    R"("router_coarse_gemm_ms":{coarse_gemm_ms:g},)"
                    R"("router_scan_ms":{scan_ms:g},"router_select_ms":{select_ms:g},)"
                    R"("router_leaf_ms":{leaf_ms:g},"router_candidates":{candidates},)"
                    R"("router_refinements":{refinements},)"
                    R"("router_distinct_coarse_clusters":{distinct_coarse_clusters},)"
                    R"("router_distinct_leaves":{distinct_leaves})",
                    "prepare_ms"_a = route_profile.prepare_ms,
                    "coarse_ms"_a = route_profile.coarse_ms,
                    "coarse_gemm_ms"_a = route_profile.coarse_gemm_ms,
                    "scan_ms"_a = route_profile.scan_ms,
                    "select_ms"_a = route_profile.select_ms,
                    "leaf_ms"_a = route_profile.leaf_ms,
                    "candidates"_a = route_profile.candidates,
                    "refinements"_a = route_profile.refinements,
                    "distinct_coarse_clusters"_a = route_profile.distinct_coarse_clusters,
                    "distinct_leaves"_a = route_profile.distinct_leaves);
            }
            write_row_tail(row, ctx, result);
            mars::print_line("{row}}}", "row"_a = row);
        };
        const auto disks = disk_reads();
        const auto pass_result =
            mars::search::sequential(request_of(ctx), batch_of(ctx), ctx.eng.team(), around);
        mars::print_tagged("RUN",
                           "mode=sequential pass={pass} queries={queries} wall_ms={wall_ms:g} "
                           "qps={qps:g}",
                           "pass"_a = pass,
                           "queries"_a = ctx.query_ids.size(),
                           "wall_ms"_a = pass_result.wall_ms,
                           "qps"_a = pass_result.qps());
        print_uring_pass(pass);
        print_disk_pass(pass, ctx.setting.id, disks, pass_result.wall_ms);
    }
}
}  // namespace

}  // namespace mars::app

int main(int argc, char** argv) {
    mars::set_log_sink(mars::print_log);
    using namespace mars::app;
    try {
        search_options options;
        try {
            options = mars::app::parse_search_options(argc, argv);
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()) == "help") {
                mars::print_line("{usage}", "usage"_a = mars::app::search_usage());
                return 0;
            }
            mars::print_stderr("{error}\n\n{usage}",
                               "error"_a = error.what(),
                               "usage"_a = mars::app::search_usage());
            return 2;
        }
        if (options.print_config) {
            std::string device;
            const auto config =
                mars::app::engine_config_of(options, mars::device_profile(options.device, device));
            mars::print_line(R"({{"options":{options},"io":"{io}","library":{library},)"
                             R"("kernels":{{"refine":"{refine}","rerank":"{rerank}"}}}})",
                             "options"_a = mars::app::options_json(options, device),
                             "io"_a = options.all_ram() ? "none" : "sync",
                             "library"_a = config.device.json(),
                             "refine"_a = config.kernels.refine,
                             "rerank"_a = config.kernels.rerank);
            return 0;
        }
        size_t num_queries = 0, dim = 0, tokens = 0;
        const auto queries = mars::load_query(tokens, num_queries, dim, options.queries.c_str());
        if (!mars::search::supported_query_tokens(tokens))
            throw std::invalid_argument("queries must have 16, 32 or 64 tokens each");
        apply_tuning(options, tokens);
        const auto query_ids = select_queries(options, num_queries);
        const auto settings = make_search_settings(options);
        const engine eng(options);
        mars::print_tagged(
            "CONFIG", "{options}", "options"_a = mars::app::options_json(options, eng.device()));
        if (dim != eng.searcher().shape().dim || !tokens)
            throw std::runtime_error("query dimensions mismatch");
        if (options.warmup) {
            // --warmup N: the first N selected queries at the first setting, in the same execution
            // mode, before any measured pass and without rows or counters, so that a fresh
            // process's start-up cost (cold caches, first reads, first-use indexes) stays out of
            // the first setting's numbers.
            const auto& first = settings.front();
            const std::vector<size_t> warm(
                query_ids.begin(),
                query_ids.begin() + long(std::min(options.warmup, query_ids.size())));
            const auto runtime = params_of(options, first);
            const run_context ctx{options, eng, queries, warm, runtime, first, tokens, dim};
            const double wall_ms = eng.run(request_of(ctx), batch_of(ctx)).wall_ms;
            uring_last = mars::io::uring_reader::process_totals();
            mars::print_tagged("WARMUP",
                               "queries={queries} setting={setting} wall_ms={wall_ms:g}",
                               "queries"_a = warm.size(),
                               "setting"_a = first.id,
                               "wall_ms"_a = wall_ms);
        }
        for (const auto& setting : settings) {
            const auto runtime = params_of(options, setting);
            const run_context ctx{options, eng, queries, query_ids, runtime, setting, tokens, dim};
            if (options.arrival_qps > 0)
                run_continuous(ctx);
            else if (options.lanes > 1)
                run_concurrent(ctx);
            else
                run_sequential(ctx);
        }
        if (mars::io::uring_reader::shared_sq_threads())
            mars::print_tagged("URING",
                               "shared_sq_threads={sq_threads} attached_rings={rings}",
                               "sq_threads"_a = mars::io::uring_reader::shared_sq_threads(),
                               "rings"_a = mars::io::uring_reader::shared_sq_rings());
        const auto st = eng.pool()->stats();
        mars::print_tagged(
            "POOL",
            "workers={workers} jobs={jobs} slots={slots} caller_slots={caller_slots} sleeps={sleeps}",
            "workers"_a = eng.pool()->size(),
            "jobs"_a = st.jobs,
            "slots"_a = st.slots,
            "caller_slots"_a = st.caller_slots,
            "sleeps"_a = st.sleeps);
    } catch (const std::exception& error) {
        mars::print_stderr("{error}", "error"_a = error.what());
        return 1;
    }
}
