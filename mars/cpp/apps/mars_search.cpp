// mars_search: multi-vector search over a bundle. Loads it through search::searcher with each
// tier in DRAM or on SSD, runs the queries one at a time, in lanes, or through the cross-query
// pipeline, and prints one JSON row per query plus per-pass summary lines ([RUN], [URING],
// [DISK]). Options: apps/search_options.hpp (mars_search --help).
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <omp.h>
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
#include "exec/affinity.hpp"
#include "exec/team.hpp"
#include "io/bulk_read.hpp"
#include "io/fetch.hpp"
#include "io/load_steps.hpp"
#include "io/uring_reader.hpp"
#include "kernels/registry.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/schedule/schedule.hpp"
#include "search/searcher.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/progressive.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "search/stages/routing/router_pg.hpp"
#include "search_options.hpp"
#include "storage/bundle.hpp"
#include "trace/pmu_marks.hpp"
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

// The process's resident set size now, in KiB.
long current_rss_kib() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("VmRSS:", 0) == 0)
            return std::stol(line.substr(6));
    throw std::runtime_error("cannot read process RSS");
}

// User plus system CPU time, in ms.
double cpu_ms(const rusage& r) {
    return 1000.0 * (r.ru_utime.tv_sec + r.ru_stime.tv_sec) +
           (r.ru_utime.tv_usec + r.ru_stime.tv_usec) / 1000.0;
}

size_t positive(const std::string& text, const char* what) {
    size_t used = 0;
    unsigned long long n = 0;
    try {
        n = std::stoull(text, &used);
    } catch (...) {
        used = 0;
    }
    if (text.empty() || text[0] == '-' || used != text.size() || !n)
        throw std::invalid_argument(std::string(what) + " must be a positive integer, got " + text);
    return size_t(n);
}

// One search setting of the run: a --plan row, or the options' own.
struct search_setting {
    std::string id;
    size_t probe, k_doc, shortlist;
    double c_shortlist;  // the adaptive shortlist's confidence; 0: the fixed `shortlist`
    double c_low;        // progressive reranking's confidence
};

// The run's settings (n_probe, K_doc, C_shortlist or a fixed shortlist, C_low): one from the
// options, or the rows of --plan, "ID N_PROBE K_DOC" with the options' C_shortlist or shortlist
// and C_low; a fourth column is C_shortlist when written as a decimal in (0.5, 1), else a fixed
// shortlist size; a fifth column is C_low (0, or a decimal in (0.5, 1)).
std::vector<search_setting> make_search_settings(const search_options& o) {
    if (o.plan.empty())
        return {{"default", o.nprobe, o.k_doc, o.shortlist, o.c_shortlist, o.c_low}};
    std::ifstream in(o.plan);
    if (!in)
        throw std::runtime_error("cannot open search plan " + o.plan);
    std::vector<search_setting> settings;
    std::string line;
    std::set<std::string> names;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#')
            continue;
        std::istringstream row(line);
        std::string id, np, cc, ss, cl, extra;
        if (!(row >> id >> np >> cc) || (row >> ss && row >> cl && row >> extra))
            throw std::invalid_argument(
                "search plan rows are ID N_PROBE K_DOC [C_SHORTLIST|SHORTLIST [C_LOW]]");
        if (id.find_first_not_of(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
                std::string::npos ||
            !names.insert(id).second)
            throw std::invalid_argument("invalid or duplicate search plan ID");
        search_setting entry{id, positive(np, "N_PROBE"), positive(cc, "K_DOC"), 0, 0, o.c_low};
        if (!cl.empty()) {
            size_t used = 0;
            try {
                entry.c_low = std::stod(cl, &used);
            } catch (...) {
                used = 0;
            }
            if (used != cl.size() || !(entry.c_low == 0 || (entry.c_low > 0.5 && entry.c_low < 1)))
                throw std::invalid_argument("search plan C_LOW must be 0 or in (0.5, 1), got " +
                                            cl);
        }
        if (ss.empty() && o.c_shortlist > 0) {
            entry.c_shortlist = o.c_shortlist;
            if (o.k > entry.k_doc)
                throw std::invalid_argument("search plan requires K <= K_DOC");
            entry.shortlist = std::min(o.shortlist, entry.k_doc);
        } else if (ss.empty()) {
            entry.shortlist =
                std::min(o.shortlist, entry.k_doc);  // --shortlist N or --c-shortlist 0
            if (entry.shortlist < o.k)
                throw std::invalid_argument("search plan requires K <= SHORTLIST <= K_DOC");
        } else if (ss.find('.') != std::string::npos) {
            size_t used = 0;
            try {
                entry.c_shortlist = std::stod(ss, &used);
            } catch (...) {
                used = 0;
            }
            if (used != ss.size() || !(entry.c_shortlist > 0.5 && entry.c_shortlist < 1))
                throw std::invalid_argument("search plan C_SHORTLIST must be in (0.5, 1), got " +
                                            ss);
            if (o.k > entry.k_doc)
                throw std::invalid_argument("search plan requires K <= K_DOC");
            entry.shortlist =
                std::min(o.shortlist, entry.k_doc);  // unused by the cut; the calibration window
        } else {
            entry.shortlist = positive(ss, "SHORTLIST");
            if (entry.shortlist < o.k || entry.shortlist > entry.k_doc)
                throw std::invalid_argument("search plan requires K <= SHORTLIST <= K_DOC");
        }
        settings.push_back(entry);
    }
    if (settings.empty())
        throw std::invalid_argument("empty search plan");
    return settings;
}

// Query ids: --query-ids, else first .. first + count.
std::vector<size_t> select_queries(const search_options& o, size_t nq) {
    std::vector<size_t> ids;
    if (!o.query_ids.empty()) {
        std::ifstream in(o.query_ids);
        if (!in)
            throw std::runtime_error("cannot open query ids " + o.query_ids);
        std::string word;
        std::set<size_t> seen;
        while (in >> word) {
            size_t id = word == "0" ? 0 : positive(word, "query id");
            if (id >= nq || !seen.insert(id).second)
                throw std::invalid_argument("invalid or duplicate query id");
            ids.push_back(id);
        }
        if (ids.empty())
            throw std::invalid_argument("empty query id file");
    } else {
        if (o.first >= nq)
            throw std::invalid_argument("--first outside the query file");
        ids.resize(nq - o.first);
        std::iota(ids.begin(), ids.end(), o.first);
    }
    if (o.count && o.count < ids.size())
        ids.resize(o.count);
    return ids;
}

// Appends ,"NAME":[id,...] to a JSON row.
void write_ids(std::string& out, const char* name, const std::vector<size_t>& ids) {
    fmt::format_to(std::back_inserter(out),
                   R"(,"{name}":[{ids}])",
                   "name"_a = name,
                   "ids"_a = fmt::join(ids, ","));
}

// --progressive-audit: progressive reranking's thresholds and, per shortlisted document, its bounds,
// decision and 8-bit score, with floats printed exactly (9 significant digits) so that ties and
// boundary cases can be checked. The decisions (uint8_t) print as numbers.
void write_progressive_audit(std::string& out, const mars::trace::progressive_audit& a) {
    fmt::format_to(std::back_inserter(out),
                   R"(,"progressive_audit":{{"k":{k},"m":{m},"tau_k":{tau_k:.9g},)"
                   R"("above_k":{above_k:.9g},"tau_m":{tau_m:.9g})",
                   "k"_a = a.k,
                   "m"_a = a.m,
                   "tau_k"_a = a.tau_k,
                   "above_k"_a = a.above_k,
                   "tau_m"_a = a.tau_m);
    write_ids(out, "docs", a.docs);
    fmt::format_to(std::back_inserter(out),
                   R"(,"lo":[{lo:.9g}],"hi":[{hi:.9g}],"exact8":[{exact8:.9g}],)"
                   R"("decision":[{decision}]}})",
                   "lo"_a = fmt::join(a.lo, ","),
                   "hi"_a = fmt::join(a.hi, ","),
                   "exact8"_a = fmt::join(a.exact8, ","),
                   "decision"_a = fmt::join(a.decision, ","));
}

// Everything a driver needs for one search setting.
struct run_context {
    const search_options& o;
    const std::string& io;  // the effective --io: pipeline | sync | none (every tier in RAM)
    const mars::search::searcher& searcher;
    const mars::exec::team& team;  // one query at a time; lanes and pipelines make their own
    mars::exec::pool* pool;
    const mars::search::disk_search_options& cfg;
    const std::vector<float>& queries;
    const std::vector<size_t>& query_ids;
    const mars::search_params& runtime;
    const search_setting& setting;
    size_t tokens, dim, threads;
};

mars::search::request request_of(const run_context& ctx) {
    mars::search::request r;
    r.searcher = &ctx.searcher;
    r.params = ctx.runtime;
    r.options = ctx.cfg;
    r.k = ctx.o.k;
    r.pipeline_depth = ctx.o.pipeline_depth;
    return r;
}

mars::search::batch batch_of(const run_context& ctx) {
    mars::search::batch b;
    b.queries = ctx.queries.data();
    b.tokens = ctx.tokens;
    b.dim = ctx.dim;
    b.rows = ctx.query_ids;
    return b;
}

mars::search::lane_options lane_options_of(const run_context& ctx) {
    mars::search::lane_options l;
    l.lanes = ctx.o.lanes;
    l.lane_threads = std::max<size_t>(1, ctx.threads / ctx.o.lanes);
    l.pool = ctx.pool;
    l.sibling_lanes = ctx.o.lane_siblings;
    return l;
}

// The fields every query row starts with.
void write_row_head(
    std::string& out, const run_context& ctx, size_t q, size_t pass, const char* mode) {
    const auto& r = ctx.runtime;
    fmt::format_to(
        std::back_inserter(out),
        R"({{"query":{query},"pass":{pass},"mode":"{mode}","config":"{config}",)"
        R"("nprobe":{nprobe},"k_doc":{k_doc},)"
        R"("shortlist_cap":{shortlist_cap},"c_shortlist":{c_shortlist:g},"c_low":{c_low:g},)"
        R"("tiers":"{tiers}","io":"{io}","threads":{threads},"lanes":{lanes})",
        "query"_a = ctx.query_ids[q],
        "pass"_a = pass,
        "mode"_a = mode,
        "config"_a = ctx.setting.id,
        "nprobe"_a = r.nprobe,
        "k_doc"_a = r.k_doc,
        "shortlist_cap"_a = r.shortlist,
        "c_shortlist"_a = r.c_shortlist,
        "c_low"_a = r.c_low,
        "tiers"_a = ctx.o.tiers(),
        "io"_a = ctx.io,
        "threads"_a = ctx.threads,
        "lanes"_a = ctx.o.lanes);
}

void write_row_tail(std::string& out, const run_context& ctx, const mars::search::result& r) {
    mars::trace::write_json_fields(out, r.trace);
    write_ids(out, "ids", r.ids);
    if (ctx.o.trace)
        write_ids(out, "shortlist_ids", r.trace.shortlist_ids);
    if (ctx.o.trace_candidates)
        write_ids(out, "candidate_ids", r.trace.candidate_ids);
    if (!r.trace.progressive.docs.empty())
        write_progressive_audit(out, r.trace.progressive);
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
        if (const auto p = name.rfind('p'); p != std::string::npos && name.find('n', 4) < p) {
            partitioned.insert(name.substr(0, p));  // nvmeXnYpZ: a partition of nvmeXnY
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
// --pmu-events: the [PMU] totals over every thread for the pass just run, per phase: calls (merges
// run = queries for reduce), then cycles, instructions and the three events.
void print_pmu_pass(size_t pass, const std::string& setting) {
    if (!mars::pmu::configured())
        return;
    int threads = 0;
    const auto t = mars::pmu::take(&threads);
    std::string line =
        fmt::format("pass={} setting={} threads={} foreign={}", pass, setting, threads, t.foreign);
    const char* names[4] = {"q", "scan", "reduce", "append"};
    for (int s = 0; s < 4; ++s)
        line += fmt::format(" {}={},{},{},{},{},{}",
                            names[s],
                            t.calls[s],
                            t.acc[s][0],
                            t.acc[s][1],
                            t.acc[s][2],
                            t.acc[s][3],
                            t.acc[s][4]);
    mars::print_tagged("PMU", "{line}", "line"_a = line);
}

void run_concurrent(const run_context& ctx, bool pipelined) {
    const auto& o = ctx.o;
    if (o.route_only)
        throw std::invalid_argument("--route-only runs one query at a time (--lanes 1)");
    const auto request = request_of(ctx);
    const auto batch = batch_of(ctx);
    const char* mode = pipelined ? "pipelined" : "lanes";
    for (size_t pass = 0; pass < o.passes; ++pass) {
        const auto lanes = lane_options_of(ctx);
        const auto disks = disk_reads();
        const auto p = !pipelined    ? mars::search::lanes(request, batch, lanes)
                       : o.lanes > 1 ? mars::search::pipelined_lanes(request, batch, lanes)
                                     : mars::search::pipelined(request, batch, ctx.team);
        mars::print_tagged("RUN",
                           "mode={mode} pass={pass} queries={queries} lanes={lanes} "
                           "wall_ms={wall_ms:g} qps={qps:g} arrival_qps=0",
                           "mode"_a = mode,
                           "pass"_a = pass,
                           "queries"_a = ctx.query_ids.size(),
                           "lanes"_a = o.lanes,
                           "wall_ms"_a = p.wall_ms,
                           "qps"_a = p.qps());
        print_uring_pass(pass);
        print_disk_pass(pass, ctx.setting.id, disks, p.wall_ms);
        print_pmu_pass(pass, ctx.setting.id);
        for (size_t q = 0; q < ctx.query_ids.size(); ++q) {
            const auto& r = p.queries[q];
            std::string row;
            write_row_head(row, ctx, q, pass, mode);
            fmt::format_to(std::back_inserter(row),
                           R"(,"lane":{lane},"start_ms":{start_ms:g},"arrival_ms":0,)"
                           R"("latency_ms":{latency_ms:g},"pass_wall_ms":{pass_wall_ms:g},)"
                           R"("pass_qps":{pass_qps:g},"ms":{ms:g})",
                           "lane"_a = r.lane,
                           "start_ms"_a = r.start_ms,
                           "latency_ms"_a = r.latency_ms,
                           "pass_wall_ms"_a = p.wall_ms,
                           "pass_qps"_a = p.qps(),
                           "ms"_a = r.ms);
            write_row_tail(row, ctx, r);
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
    const auto& o = ctx.o;
    const double warm_ms = o.arrival_warmup_s * 1000, end_ms = warm_ms + o.arrival_window_s * 1000;
    const auto arrivals = mars::search::continuous_arrivals(o.arrival_qps, end_ms, o.arrival_seed);
    std::vector<size_t> rows(arrivals.size());
    for (size_t i = 0; i < rows.size(); ++i)
        rows[i] = ctx.query_ids[i % ctx.query_ids.size()];
    const run_context view{ctx.o,
                           ctx.io,
                           ctx.searcher,
                           ctx.team,
                           ctx.pool,
                           ctx.cfg,
                           ctx.queries,
                           rows,
                           ctx.runtime,
                           ctx.setting,
                           ctx.tokens,
                           ctx.dim,
                           ctx.threads};
    auto lanes = lane_options_of(ctx);
    lanes.arrivals = &arrivals;
    lanes.drain_deadline_ms = end_ms + o.drain_timeout_s * 1000;
    const auto disks = disk_reads();
    const auto p = mars::search::lanes(request_of(view), batch_of(view), lanes);
    size_t in_window = 0, censored = 0, in_window_censored = 0;
    for (size_t q = 0; q < rows.size(); ++q) {
        const bool w = arrivals[q] >= warm_ms;
        in_window += w;
        censored += p.queries[q].censored;
        in_window_censored += w && p.queries[q].censored;
    }
    mars::print_tagged("RUN",
                       "mode=continuous pass=0 queries={queries} lanes={lanes} wall_ms={wall_ms:g} "
                       "qps={qps:g} arrival_qps={arrival_qps:g} warmup_ms={warmup_ms:g} "
                       "window_end_ms={window_end_ms:g} in_window={in_window} censored={censored} "
                       "in_window_censored={in_window_censored}",
                       "queries"_a = rows.size(),
                       "lanes"_a = o.lanes,
                       "wall_ms"_a = p.wall_ms,
                       "qps"_a = p.qps(),
                       "arrival_qps"_a = o.arrival_qps,
                       "warmup_ms"_a = warm_ms,
                       "window_end_ms"_a = end_ms,
                       "in_window"_a = in_window,
                       "censored"_a = censored,
                       "in_window_censored"_a = in_window_censored);
    print_uring_pass(0);
    print_disk_pass(0, ctx.setting.id, disks, p.wall_ms);
    for (size_t q = 0; q < rows.size(); ++q) {
        const auto& r = p.queries[q];
        std::string row;
        write_row_head(row, view, q, 0, "continuous");
        fmt::format_to(
            std::back_inserter(row),
            R"(,"seq":{seq},"lane":{lane},"start_ms":{start_ms:g},"arrival_ms":{arrival_ms:g},)"
            R"("latency_ms":{latency_ms:g},"in_window":{in_window},"censored":{censored},)"
            R"("pass_wall_ms":{pass_wall_ms:g},"ms":{ms:g})",
            "seq"_a = q,
            "lane"_a = r.lane,
            "start_ms"_a = r.start_ms,
            "arrival_ms"_a = r.arrival_ms,
            "latency_ms"_a = r.latency_ms,
            "in_window"_a = arrivals[q] >= warm_ms ? "true" : "false",
            "censored"_a = r.censored ? "true" : "false",
            "pass_wall_ms"_a = p.wall_ms,
            "ms"_a = r.ms);
        if (!r.censored)
            write_row_tail(row, view, r);
        mars::print_line("{row}}}", "row"_a = row);
    }
}

// --rerank-calibrate: the adaptive shortlist's gamma from the queries' traced one-bit scores R,
// 8-bit scores S and variances V, in query order. Fit on the first half: the slope a of S on R
// within queries (each query has its own intercept), the residuals e = S - a R centred per query,
// and s0^2 = mean e^2 / V. Checked on the second half: e / (s0 sqrt(V)) should be standard
// normal, and so should the rule's own quantity, (e_d - e_ref) / (s0 sqrt(V_d + V_ref)), for the
// documents below the k-th (ref). Prints [CALIBRATE] with gamma = s0 / a.
void print_calibration(const std::vector<mars::trace::rerank_calibration>& queries,
                       size_t k,
                       const std::string& id) {
    const size_t n = queries.size(), half = n / 2;
    if (half < 10)
        throw std::invalid_argument("--rerank-calibrate needs at least 20 queries");
    auto mean = [](const std::vector<float>& x) {
        double m = 0;
        for (float v : x)
            m += v;
        return x.empty() ? 0.0 : m / double(x.size());
    };
    double xy = 0, xx = 0;
    for (size_t q = 0; q < half; ++q) {
        const auto& c = queries[q];
        const double mr = mean(c.r), ms = mean(c.s);
        for (size_t j = 0; j < c.r.size(); ++j)
            xy += (c.r[j] - mr) * (c.s[j] - ms), xx += (c.r[j] - mr) * (c.r[j] - mr);
    }
    if (!(xx > 0))
        throw std::runtime_error("--rerank-calibrate: no spread in the 1-bit scores");
    const double a = xy / xx;
    auto residuals = [&](const mars::trace::rerank_calibration& c) {
        std::vector<double> e(c.r.size());
        double m = 0;
        for (size_t j = 0; j < e.size(); ++j)
            m += e[j] = c.s[j] - a * c.r[j];
        for (auto& x : e)
            x -= e.empty() ? 0 : m / double(e.size());
        return e;
    };
    double sum = 0;
    size_t count = 0;
    for (size_t q = 0; q < half; ++q) {
        const auto e = residuals(queries[q]);
        for (size_t j = 0; j < e.size(); ++j)
            if (queries[q].v[j] > 0)
                sum += e[j] * e[j] / queries[q].v[j], ++count;
    }
    const double s0 = std::sqrt(sum / double(std::max<size_t>(count, 1)));
    std::vector<double> z, d;
    for (size_t q = half; q < n; ++q) {
        const auto& c = queries[q];
        const auto e = residuals(c);
        for (size_t j = 0; j < e.size(); ++j)
            if (c.v[j] > 0)
                z.push_back(e[j] / (s0 * std::sqrt(c.v[j])));
        if (e.size() > k)
            for (size_t j = k; j < e.size(); ++j)
                d.push_back((e[j] - e[k - 1]) / (s0 * std::sqrt(c.v[j] + c.v[k - 1])));
    }
    auto sd = [](const std::vector<double>& x) {
        double m = 0, s = 0;
        for (double v : x)
            m += v;
        m /= double(std::max<size_t>(x.size(), 1));
        for (double v : x)
            s += (v - m) * (v - m);
        return std::make_pair(m, std::sqrt(s / double(std::max<size_t>(x.size(), 1))));
    };
    auto quantiles = [](std::vector<double> x, bool absolute) {
        for (auto& v : x)
            v = absolute ? std::abs(v) : v;
        std::sort(x.begin(), x.end());
        auto at = [&](double p) {
            return x.empty() ? 0.0 : x[std::min(x.size() - 1, size_t(p * double(x.size())))];
        };
        return fmt::format("{q95:.3g}/{q99:.3g}/{q999:.3g}",
                           "q95"_a = at(0.95),
                           "q99"_a = at(0.99),
                           "q999"_a = at(0.999));
    };
    const auto [zm, zs] = sd(z);
    const auto [dm, ds] = sd(d);
    mars::print_tagged("CALIBRATE",
                       "setting={setting} queries={queries} fit={fit} check={check} "
                       "slope={slope:g} s0={s0:g} gamma={gamma:g} | check: sd {z_sd:g} "
                       "mean {z_mean:g} |z| q95/q99/q99.9 {z_quantiles} (normal 1.96/2.58/3.29); "
                       "vs k-th: sd {d_sd:g} mean {d_mean:g} q95/q99/q99.9 {d_quantiles} "
                       "(normal 1.64/2.33/3.09) -> gamma {gamma:g} (built in 0.23)",
                       "setting"_a = id,
                       "queries"_a = n,
                       "fit"_a = half,
                       "check"_a = n - half,
                       "slope"_a = a,
                       "s0"_a = s0,
                       "gamma"_a = s0 / a,
                       "z_sd"_a = zs,
                       "z_mean"_a = zm,
                       "z_quantiles"_a = quantiles(z, true),
                       "d_sd"_a = ds,
                       "d_mean"_a = dm,
                       "d_quantiles"_a = quantiles(d, false));
}

// Runs the queries one at a time, with process-wide counters (read bytes, CPU time, context
// switches, memory) per query in its row.
void run_sequential(const run_context& ctx) {
    const auto& o = ctx.o;
    const auto& stage1 = ctx.searcher.stage1();
    std::vector<mars::trace::rerank_calibration> calibration;
    for (size_t pass = 0; pass < o.passes; ++pass) {
        auto around = [&](size_t q, const std::function<const mars::search::result&()>& search) {
            const auto read_before = process_read_bytes();
            rusage before{}, after{};
            getrusage(RUSAGE_SELF, &before);
            const auto pmu_before = mars::pmu::mine();
            const auto pmu_q = mars::pmu::begin();
            const auto& result = search();
            mars::pmu::end(mars::pmu::query, pmu_q);
            getrusage(RUSAGE_SELF, &after);
            const auto read_bytes = process_read_bytes() - read_before;
            if (o.rerank_calibrate && pass == 0)
                calibration.push_back(result.trace.calibration);
            std::string row;
            write_row_head(row, ctx, q, pass, "sequential");
            fmt::format_to(std::back_inserter(row),
                           R"(,"routing":"batched","route_only":{route_only},)"
                           R"("ms":{ms:g},"cpu_ms":{cpu_ms:g},"residual_bits":{residual_bits},)"
                           R"("voluntary_csw":{voluntary_csw},"involuntary_csw":{involuntary_csw},)"
                           R"("process_read_bytes":{process_read_bytes},)"
                           R"("peak_rss_kib":{peak_rss_kib},"rss_kib":{rss_kib})",
                           "route_only"_a = o.route_only ? "true" : "false",
                           "ms"_a = result.ms,
                           "cpu_ms"_a = cpu_ms(after) - cpu_ms(before),
                           "residual_bits"_a = ctx.searcher.residual()->residual_bits(),
                           "voluntary_csw"_a = after.ru_nvcsw - before.ru_nvcsw,
                           "involuntary_csw"_a = after.ru_nivcsw - before.ru_nivcsw,
                           "process_read_bytes"_a = read_bytes,
                           "peak_rss_kib"_a = after.ru_maxrss,
                           "rss_kib"_a = current_rss_kib());
            if (mars::pmu::st().on) {
                auto d = mars::pmu::mine();
                for (int s = 0; s < mars::pmu::slots; ++s)
                    for (int i = 0; i < mars::pmu::N; ++i)
                        d.acc[s][i] -= pmu_before.acc[s][i];
                d.foreign -= pmu_before.foreign;
                const auto& a = d.acc;
                const char* names[4] = {"q", "scan", "reduce", "append"};
                fmt::format_to(std::back_inserter(row), R"(,"pmu_foreign":{})", d.foreign);
                for (int s = 0; s < 4; ++s)
                    fmt::format_to(std::back_inserter(row),
                                   R"(,"pmu_{}":[{},{},{},{},{}])",
                                   names[s],
                                   a[s][0],
                                   a[s][1],
                                   a[s][2],
                                   a[s][3],
                                   a[s][4]);
            }
            {
                const auto& rp =
                    mars::search::router_pg::last_profile();  // this thread's last route
                fmt::format_to(std::back_inserter(row),
                               R"(,"router_prepare_ms":{prepare_ms:g},)"
                               R"("router_coarse_ms":{coarse_ms:g},)"
                               R"("router_coarse_gemm_ms":{coarse_gemm_ms:g},)"
                               R"("router_scan_ms":{scan_ms:g},"router_select_ms":{select_ms:g},)"
                               R"("router_leaf_ms":{leaf_ms:g},"router_candidates":{candidates},)"
                               R"("router_refinements":{refinements},)"
                               R"("router_distinct_buckets":{distinct_buckets},)"
                               R"("router_distinct_leaves":{distinct_leaves})",
                               "prepare_ms"_a = rp.prepare_ms,
                               "coarse_ms"_a = rp.coarse_ms,
                               "coarse_gemm_ms"_a = rp.coarse_gemm_ms,
                               "scan_ms"_a = rp.scan_ms,
                               "select_ms"_a = rp.select_ms,
                               "leaf_ms"_a = rp.leaf_ms,
                               "candidates"_a = rp.candidates,
                               "refinements"_a = rp.refinements,
                               "distinct_buckets"_a = rp.distinct_buckets,
                               "distinct_leaves"_a = rp.distinct_leaves);
            }
            write_row_tail(row, ctx, result);
            const auto& stats = result.trace;
            if (o.route_only) {
                // Outside query timing: rows of [bucket id, visits, tokens, packed scan bytes].
                std::map<size_t, size_t> counts;
                for (const auto& route : stats.cluster_routes)
                    for (auto cid : route)
                        ++counts[cid];
                size_t visits = 0;
                row += R"(,"clusters":[)";
                bool first = true;
                for (auto [cid, count] : counts) {
                    size_t n = stage1.packed_cluster_token_count(cid),
                           b = mars::rabitq::fastscan::kBatchSize;
                    size_t bytes = ((n + b - 1) / b) * b * stage1.code_bytes_per_vector() +
                                   n * (sizeof(float) + sizeof(int));
                    visits += count;
                    fmt::format_to(std::back_inserter(row),
                                   "{comma}[{bucket},{visits},{tokens},{bytes}]",
                                   "comma"_a = first ? "" : ",",
                                   "bucket"_a = cid,
                                   "visits"_a = count,
                                   "tokens"_a = n,
                                   "bytes"_a = bytes);
                    first = false;
                }
                fmt::format_to(std::back_inserter(row),
                               R"(],"cluster_visits":{visits},"distinct_clusters":{distinct})",
                               "visits"_a = visits,
                               "distinct"_a = counts.size());
                if (o.route_only) {  // each query token's buckets, in router order
                    row += R"(,"routes":[)";
                    for (size_t t = 0; t < stats.cluster_routes.size(); ++t)
                        fmt::format_to(std::back_inserter(row),
                                       "{comma}[{buckets}]",
                                       "comma"_a = t ? "," : "",
                                       "buckets"_a = fmt::join(stats.cluster_routes[t], ","));
                    row += "]";
                }
            }
            mars::print_line("{row}}}", "row"_a = row);
        };
        const auto disks = disk_reads();
        const auto p = mars::search::sequential(request_of(ctx), batch_of(ctx), ctx.team, around);
        mars::print_tagged("RUN",
                           "mode=sequential pass={pass} queries={queries} wall_ms={wall_ms:g} "
                           "qps={qps:g}",
                           "pass"_a = pass,
                           "queries"_a = ctx.query_ids.size(),
                           "wall_ms"_a = p.wall_ms,
                           "qps"_a = p.qps());
        print_uring_pass(pass);
        print_disk_pass(pass, ctx.setting.id, disks, p.wall_ms);
        print_pmu_pass(pass, ctx.setting.id);
    }
    if (o.rerank_calibrate)
        print_calibration(calibration, o.k, ctx.setting.id);
}
}  // namespace

}  // namespace mars::app

int main(int argc, char** argv) {
    using namespace mars::app;
    try {
        search_options o;
        try {
            o = mars::app::parse_search_options(argc, argv);
            mars::kernels::set_amx_schedule(mars::kernels::parse_amx_schedule(o.amx_schedule));
        } catch (const std::invalid_argument& e) {
            if (std::string(e.what()) == "help") {
                mars::print_line("{usage}", "usage"_a = mars::app::search_usage());
                return 0;
            }
            mars::print_stderr(
                "{error}\n\n{usage}", "error"_a = e.what(), "usage"_a = mars::app::search_usage());
            return 2;
        }
        mars::search::open_dumps(o.dump_shortlist,
                                 o.dump_intervals);  // the error models' records (off: no-op)
        mars::io::set_huge_pages(o.huge_pages);      // before any tier is loaded
        mars::pmu::configure(o.pmu_events);          // before the search threads start (off: no-op)
        const size_t threads = o.threads ? o.threads : mars::exec::allowed_cpus().size();
        // --io applies to the SSD tiers. The pipeline splits the residual stage's reads, so it
        // needs the residual tier on SSD.
        std::string io = o.io;
        if (o.all_ram())
            io = "none";
        else if (io == "pipeline" && o.residual_ram) {
            mars::print_line(">>> --io pipeline needs the residual tier on SSD: running --io sync");
            io = "sync";
        }
        search_options effective = o;
        effective.io = io == "none" ? "sync" : io;
        std::string device;
        const auto library =
            mars::app::library_settings(effective, mars::app::device_profile(o.device, device));
        if (o.print_config) {
            mars::print_line(R"({{"options":{options},"io":"{io}","library":{library}}})",
                             "options"_a = mars::app::options_json(o, device),
                             "io"_a = io,
                             "library"_a = library.json());
            return 0;
        }
        // Residual precision: 8 bits when the bundle has an 8-bit residual tier, else 4.
        const unsigned residual_bits =
            mars::storage::bundle(o.bundle).tier_file("residual8").empty() ? 4 : 8;
        if (residual_bits == 4)
            mars::print_line(">>> Bundle has no 8-bit residual tier: 4 bits");
        const auto bundle = mars::search::resolve_bundle(o.bundle, residual_bits);
        mars::print_line(">>> Bundle {id}: ivf={ivf} flat={flat} {residual}={residual_layout}",
                         "id"_a = bundle.bundle->id(),
                         "ivf"_a = bundle.bundle->tier_layout("ivf"),
                         "flat"_a = bundle.bundle->tier_layout("flat"),
                         "residual"_a = bundle.residual_tier,
                         "residual_layout"_a = bundle.bundle->tier_layout(bundle.residual_tier));
        mars::print_tagged("CONFIG", "{options}", "options"_a = mars::app::options_json(o, device));

        size_t nq = 0, dim = 0, tokens = 0;
        const auto queries = mars::load_query(tokens, nq, dim, o.queries.c_str());
        const auto query_ids = select_queries(o, nq);
        const auto settings = make_search_settings(o);
        // The bucket-owned scan tiles 32-token queries.
        if (tokens != 32)
            throw std::invalid_argument("the bucket-owned scan needs 32-token queries");

        // Threads: the callers (one per lane) plus the pool's workers. OpenMP regions use the
        // whole thread count.
        omp_set_dynamic(0);
        omp_set_num_threads(int(threads));
        const size_t callers = o.lanes;
        mars::exec::pool::options po;
        po.workers = threads > callers ? threads - callers : 0;
        auto pool = std::make_unique<mars::exec::pool>(po);
        const mars::exec::team team(*pool, threads);
        mars::print_tagged("THREADS",
                           "threads={threads} lanes={lanes} pool_workers={pool_workers}",
                           "threads"_a = threads,
                           "lanes"_a = o.lanes,
                           "pool_workers"_a = pool->size());

        mars::search::serving_config serving;
        serving.ivf_backend = o.ivf_ram ? "resident" : "partition";
        serving.ivf_direct = !o.ivf_ram;
        serving.flat_backend = o.flat_ivf ? "ivf" : o.flat_ram ? "resident" : "disk";
        serving.residual_backend = o.residual_ram ? "resident" : "disk";
        serving.rerank_progressive = o.progressive;
        serving.progressive_top_m = o.top_m;
        serving.progressive_z = o.progressive_z;
        serving.gamma = o.gamma;
        serving.rerank_calibrate = o.rerank_calibrate;
        serving.progressive_split = o.progressive_split;
        serving.progressive_reads = o.progressive_reads;
        serving.progressive_early = o.progressive_early;
        serving.progressive_high_query_bits = o.progressive_high_query_bits;
        serving.progressive_audit = o.progressive_audit;
        if (!o.high_plane.empty())
            serving.residual_high_backend = o.high_plane == "ram" ? "resident" : "disk";
        serving.router_probes = o.router_probes;
        serving.router_query_bits = o.router_query_bits;
        serving.router_leaves = o.router_leaves;
        serving.router_coarse = o.router_coarse;
        serving.router_leaf_kernel = o.router_leaf_kernel;
        serving.library = library;
        mars::search::scan_requirements scan;
        scan.grouped = scan.cluster_compact = true;
        mars::search::searcher searcher(bundle.inputs, serving, scan);
        if (dim != searcher.index().d || !tokens)
            throw std::runtime_error("query dimensions mismatch");
        mars::print_tagged("KERNELS",
                           "{selection}",
                           "selection"_a = mars::kernels::describe_selection(searcher.kernels()));
        rusage loaded{};
        getrusage(RUSAGE_SELF, &loaded);
        mars::print_tagged(
            "LOAD",
            "ms={ms:g} rss_kib={rss_kib} peak_rss_kib={peak_rss_kib} tiers={tiers} io={io} "
            "device={device} uring_flags={uring_flags} uring_min_depth={uring_min_depth} "
            "uring_max_depth={uring_max_depth}",
            "ms"_a = searcher.load_ms(),
            "rss_kib"_a = current_rss_kib(),
            "peak_rss_kib"_a = loaded.ru_maxrss,
            "tiers"_a = o.tiers(),
            "io"_a = io,
            "device"_a = device,
            "uring_flags"_a = library.uring.flags.value_or("none"),
            "uring_min_depth"_a = library.uring.depth.value_or(library.uring.default_depth),
            "uring_max_depth"_a =
                library.uring.max_depth.value_or(library.uring.default_max_depth));
        mars::print_tagged("LOAD-STEPS", "{steps}", "steps"_a = mars::io::describe_load_steps());
        if (library.uring.flags && library.uring.flags->find("iopoll") != std::string::npos) {
            std::ifstream pq("/sys/module/nvme/parameters/poll_queues");
            size_t n = 0;
            if (!(pq >> n) || !n)
                mars::print_stderr(
                    "[WARN] IOPOLL without NVMe poll queues (nvme.poll_queues=0): the drive still "
                    "interrupts and nothing is gained; boot with nvme.poll_queues=N");
        }

        mars::search::disk_search_options cfg;
        cfg.concurrency = threads;
        cfg = searcher.wire(cfg);
        cfg.progressive_low_inline = o.progressive_low == "inline";
        cfg.profile = o.profile;
        cfg.route_only = o.route_only;
        cfg.trace_candidates = o.trace_candidates;
        cfg.page_mates = o.page_mates;
        // The bucket-owned scan, query tokens in groups of 4.
        cfg.scan_variant = mars::search::ivf_scan_variant::cluster_compact;
        cfg.scan_group_batch = 4;
        const bool pipelined = io == "pipeline";
        if (pipelined && o.route_only)
            throw std::invalid_argument("--route-only needs --io sync");
        if (o.warmup) {
            // --warmup N: the first N selected queries at the first setting, in the same execution
            // mode, before any measured pass and without rows or counters, so that a fresh
            // process's start-up cost (cold caches, first reads, first-use indexes) stays out of
            // the first setting's numbers.
            const auto& first = settings.front();
            mars::search_params runtime;
            runtime.nprobe = int(first.probe);
            runtime.k_doc = int(first.k_doc);
            runtime.shortlist = int(first.shortlist);
            runtime.c_shortlist = first.c_shortlist;
            runtime.c_low = first.c_low;
            const std::vector<size_t> warm(
                query_ids.begin(), query_ids.begin() + long(std::min(o.warmup, query_ids.size())));
            const run_context ctx{o,
                                  io,
                                  searcher,
                                  team,
                                  pool.get(),
                                  cfg,
                                  queries,
                                  warm,
                                  runtime,
                                  first,
                                  tokens,
                                  dim,
                                  threads};
            const auto request = request_of(ctx);
            const auto batch = batch_of(ctx);
            double wall_ms = 0;
            if (pipelined || o.lanes > 1) {
                const auto lanes = lane_options_of(ctx);
                wall_ms = (!pipelined    ? mars::search::lanes(request, batch, lanes)
                           : o.lanes > 1 ? mars::search::pipelined_lanes(request, batch, lanes)
                                         : mars::search::pipelined(request, batch, team))
                              .wall_ms;
            } else {
                wall_ms =
                    mars::search::sequential(
                        request,
                        batch,
                        team,
                        [](size_t, const std::function<const mars::search::result&()>& search) {
                            search();
                        })
                        .wall_ms;
            }
            uring_last = mars::io::uring_reader::process_totals();
            (void)mars::pmu::take();  // the warm-up's counts are not a pass's
            mars::print_tagged("WARMUP",
                               "queries={queries} setting={setting} wall_ms={wall_ms:g}",
                               "queries"_a = warm.size(),
                               "setting"_a = first.id,
                               "wall_ms"_a = wall_ms);
        }
        for (const auto& setting : settings) {
            mars::search_params runtime;
            runtime.nprobe = int(setting.probe);
            runtime.k_doc = int(setting.k_doc);
            runtime.shortlist = int(setting.shortlist);
            runtime.c_shortlist = setting.c_shortlist;
            runtime.c_low = setting.c_low;
            const run_context ctx{o,
                                  io,
                                  searcher,
                                  team,
                                  pool.get(),
                                  cfg,
                                  queries,
                                  query_ids,
                                  runtime,
                                  setting,
                                  tokens,
                                  dim,
                                  threads};
            if (o.arrival_qps > 0)
                run_continuous(ctx);
            else if (pipelined)
                run_concurrent(ctx, true);
            else if (o.lanes > 1)
                run_concurrent(ctx, false);
            else
                run_sequential(ctx);
        }
        if (mars::io::uring_reader::shared_sq_threads())
            mars::print_tagged("URING",
                               "shared_sq_threads={sq_threads} attached_rings={rings}",
                               "sq_threads"_a = mars::io::uring_reader::shared_sq_threads(),
                               "rings"_a = mars::io::uring_reader::shared_sq_rings());
        const auto st = pool->stats();
        mars::print_tagged(
            "POOL",
            "workers={workers} jobs={jobs} slots={slots} caller_slots={caller_slots} sleeps={sleeps}",
            "workers"_a = pool->size(),
            "jobs"_a = st.jobs,
            "slots"_a = st.slots,
            "caller_slots"_a = st.caller_slots,
            "sleeps"_a = st.sleeps);
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
