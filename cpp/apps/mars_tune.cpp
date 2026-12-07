// mars_tune: the fastest search setting (n_probe, K_doc, C_shortlist) for each recall target, measured
// on training queries with their ground truth, in the placement and execution the index will serve
// with. See .agents/cli.md ("Tuning") and mars_tune --help.
//
//   mars_tune INDEX QUERIES GT [--targets LIST] [--margin M] [--repeats N] [--out FILE]
//             [--k N] [--tiers I,F,R] [--threads N] [--lanes N] [--kernels K] [--device D]
//             [--queries N] [--first Q] [--query-ids FILE]
//
// The tuning itself is the library's (api/tuner.hpp), which logs its progress; mars_tune reads the
// queries and ground truth, prints the result table and writes the tuning file and plan.
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>
#include "api/tuner.hpp"
#include "core/io.hpp"
#include "core/print.hpp"
#include "engine.hpp"
#include "search/corpus_shape.hpp"
#include "search/query_tokens.hpp"
#include "search/tuning.hpp"
#include "search_options.hpp"

using namespace fmt::literals;

namespace mars::app {
namespace {
constexpr const char* kUsage = R"(Usage: mars_tune INDEX QUERIES GT [options]

Finds, for each recall target, the fastest search setting (n_probe, K_doc, C_shortlist) whose
Recall@k on the training queries QUERIES reaches the target plus a margin. GT is their ground
truth, "query document rank" per line (the exact MaxSim top k or more per query). Speed is measured
in the placement and execution given below, so tune with the options you will serve with.

Tuning
  --targets LIST    recall targets: a comma list (0.9,0.95) or FROM:TO:STEP
                    (0.90:0.99:0.01, the default)
  --margin M        a setting qualifies for target T when its training recall is at
                    least T + min(M, (1 - T) / 10): a margin of at most M (0.005) and
                    at most a tenth of the misses T allows (0.97: 0.003, 0.99: 0.001)
  --repeats N       the finalists are measured N more times, interleaved, and each
                    target takes the finalist with the highest median throughput (3)
  --gamma G|fit     the adaptive shortlist's error scale: fit it on the training
                    queries (fit), or use G. Default: INDEX/tuning.json's fitted gamma,
                    else fit it
  --no-write        do not write INDEX/tuning.json (by default this run's settings
                    replace those for the same tiers and k there; mars_search
                    --target T runs them)
  --out FILE        also write the chosen settings as a mars_search plan:
                    "tT N_PROBE K_DOC C_SHORTLIST" per reachable target
  --k N             Recall@k and results per query (100)
Placement and execution (as mars_search)
  --tiers I,F,R     ram or ssd for the IVF, flat and residual tiers (ram,ram,ssd)
  --threads N       worker threads (every allowed CPU)
  --lanes N         queries in flight (1)
  --kernels K       auto|amx|vnni|avx512|scalar (auto)
  --device D        auto|i7i|generic|FILE (auto)
Training queries
  --queries N       the first N queries from --first Q (default: all)
  --first Q         the first query (0)
  --query-ids FILE  these query ids instead
)";

struct tune_options {
    search_options search;  // index, queries, placement, execution, query selection
    std::string gt, out;
    std::string gamma = "auto";  // auto | fit | a number
    bool write = true;
    std::vector<double> targets;
    double margin = 0.005;
    size_t repeats = 3;
};

double number(const std::string& flag, const std::string& text) {
    size_t used = 0;
    double x = 0;
    try {
        x = std::stod(text, &used);
    } catch (...) {
        used = 0;
    }
    if (text.empty() || used != text.size() || !std::isfinite(x))
        throw std::invalid_argument(flag + " needs a number, got " + text);
    return x;
}

std::vector<double> parse_targets(const std::string& text) {
    std::vector<double> t;
    if (std::count(text.begin(), text.end(), ':') == 2) {
        const auto a = text.find(':'), b = text.find(':', a + 1);
        const double from = number("--targets", text.substr(0, a)),
                     to = number("--targets", text.substr(a + 1, b - a - 1)),
                     step = number("--targets", text.substr(b + 1));
        if (!(step > 0) || to < from)
            throw std::invalid_argument("--targets FROM:TO:STEP needs FROM <= TO and STEP > 0");
        for (size_t i = 0; from + double(i) * step <= to + step * 1e-6; ++i)
            t.push_back(std::round((from + double(i) * step) * 1e6) / 1e6);
    } else {
        std::stringstream in(text);
        for (std::string part; std::getline(in, part, ',');)
            t.push_back(number("--targets", part));
    }
    for (double x : t)
        if (!(x > 0 && x <= 1))
            throw std::invalid_argument("--targets: each target in (0, 1]");
    if (t.empty())
        throw std::invalid_argument("--targets: no target");
    std::sort(t.begin(), t.end());
    t.erase(std::unique(t.begin(), t.end()), t.end());
    return t;
}

// mars_tune's own flags; the rest go to mars_search's parser, minus the search knobs.
tune_options parse_tune_options(int argc, char** argv) {
    tune_options o;
    o.targets = parse_targets("0.90:0.99:0.01");
    std::vector<std::string> rest{argv[0]}, positional;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i], value;
        if (arg == "-h" || arg == "--help")
            throw std::invalid_argument("help");
        if (arg.rfind("--", 0) != 0) {
            positional.push_back(arg);
            continue;
        }
        const auto eq = arg.find('=');
        const bool has_value = eq != std::string::npos;
        if (has_value) {
            value = arg.substr(eq + 1);
            arg.resize(eq);
        }
        if (arg == "--no-write") {
            if (has_value)
                throw std::invalid_argument("--no-write takes no value");
            o.write = false;
            continue;
        }
        static const std::set<std::string> own{
            "--targets", "--margin", "--repeats", "--out", "--gamma"};
        static const std::set<std::string> shared{"--k",
                                                  "--tiers",
                                                  "--threads",
                                                  "--lanes",
                                                  "--kernels",
                                                  "--device",
                                                  "--queries",
                                                  "--first",
                                                  "--query-ids"};
        if (!own.count(arg) && !shared.count(arg))
            throw std::invalid_argument("unknown option " + arg + " (--help lists them)");
        if (!has_value) {
            if (i + 1 >= argc)
                throw std::invalid_argument(arg + " needs a value");
            value = argv[++i];
        }
        if (arg == "--targets")
            o.targets = parse_targets(value);
        else if (arg == "--margin") {
            o.margin = number(arg, value);
            if (!(o.margin >= 0 && o.margin < 1))
                throw std::invalid_argument("--margin must be in [0, 1)");
        } else if (arg == "--repeats") {
            const double r = number(arg, value);
            if (r < 0 || r != std::floor(r))
                throw std::invalid_argument("--repeats needs a nonnegative integer");
            o.repeats = size_t(r);
        } else if (arg == "--out")
            o.out = value;
        else if (arg == "--gamma") {
            if (value != "fit" && !(number(arg, value) > 0))
                throw std::invalid_argument("--gamma needs fit or a positive number");
            o.gamma = value;
        } else {
            rest.push_back(arg);
            rest.push_back(value);
        }
    }
    if (positional.size() != 3)
        throw std::invalid_argument("expected INDEX QUERIES GT (--help for usage)");
    o.gt = positional[2];
    rest.push_back(positional[0]);
    rest.push_back(positional[1]);
    std::vector<char*> args;
    for (auto& a : rest)
        args.push_back(a.data());
    o.search = parse_search_options(int(args.size()), args.data());
    o.search.k_doc = std::max(o.search.k_doc, o.search.k);
    return o;
}

// The ground truth's first k documents per query (by rank).
std::map<size_t, std::vector<size_t>> read_ground_truth(const std::string& path, size_t k) {
    std::ifstream in(path);
    if (!in)
        throw std::runtime_error("cannot open ground truth " + path);
    std::map<size_t, std::vector<std::pair<size_t, size_t>>> ranked;
    size_t query = 0, doc = 0, rank = 0;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream row(line);
        if (!(row >> query >> doc >> rank))
            throw std::invalid_argument("ground truth rows are QUERY DOCUMENT RANK: " + line);
        ranked[query].emplace_back(rank, doc);
    }
    std::map<size_t, std::vector<size_t>> truth;
    for (auto& [query, docs] : ranked) {
        std::sort(docs.begin(), docs.end());
        auto& ids = truth[query];
        for (size_t i = 0; i < std::min(k, docs.size()); ++i)
            ids.push_back(docs[i].second);
    }
    return truth;
}

}  // namespace
}  // namespace mars::app

int main(int argc, char** argv) {
    mars::set_log_sink(mars::print_log);
    using namespace mars;
    using namespace mars::app;
    tune_options options;
    try {
        options = parse_tune_options(argc, argv);
    } catch (const std::invalid_argument& error) {
        if (std::string(error.what()) == "help") {
            print_line("{usage}", "usage"_a = kUsage);
            return 0;
        }
        print_stderr("{error}\n\n{usage}", "error"_a = error.what(), "usage"_a = kUsage);
        return 2;
    }
    try {
        const auto start = std::chrono::steady_clock::now();
        const auto& search = options.search;
        size_t num_queries = 0, dim = 0, tokens = 0;
        const auto queries = load_query(tokens, num_queries, dim, search.queries.c_str());
        if (!search::supported_query_tokens(tokens))
            throw std::invalid_argument("queries must have 16, 32 or 64 tokens each");
        std::vector<size_t> rows;
        if (!search.query_ids.empty()) {
            std::ifstream in(search.query_ids);
            for (size_t id; in >> id;)
                if (id < num_queries)
                    rows.push_back(id);
            if (rows.empty())
                throw std::invalid_argument("no valid query ids in " + search.query_ids);
        } else {
            if (search.first >= num_queries)
                throw std::invalid_argument("--first outside the query file");
            for (size_t q = search.first; q < num_queries; ++q)
                rows.push_back(q);
        }
        if (search.count && search.count < rows.size())
            rows.resize(search.count);
        auto ground_truth = read_ground_truth(options.gt, search.k);
        const engine eng(search);
        if (dim != eng.searcher().shape().dim)
            throw std::runtime_error("query dimensions mismatch");
        api::tune_request request;
        request.k = search.k;
        request.query_tokens = tokens;
        request.targets = options.targets;
        request.margin = options.margin;
        request.repeats = options.repeats;
        request.gamma = options.gamma;
        request.gamma_source = "--gamma";
        request.tiers = search.tiers();
        auto outcome = api::tune(eng.shared(),
                                 search.bundle,
                                 queries.data(),
                                 dim,
                                 rows,
                                 std::move(ground_truth),
                                 request);

        const double minutes =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 60;
        print_line(
            "\nTuned on {queries} queries, Recall@{k}, tiers {tiers}, {threads} threads in "
            "{lanes} lanes, margin min({margin:g}, (1 - T) / 10): {settings} settings, {passes} "
            "passes ({full} over the rest or all of the queries; sample {sample}), "
            "{minutes:.1f} min\n",
            "queries"_a = outcome.queries,
            "k"_a = search.k,
            "tiers"_a = search.tiers(),
            "threads"_a = eng.threads(),
            "lanes"_a = search.lanes,
            "margin"_a = options.margin,
            "settings"_a = outcome.settings,
            "passes"_a = outcome.passes,
            "full"_a = outcome.full_passes,
            "sample"_a = outcome.sample,
            "minutes"_a = minutes);
        print_line("{:>7} {:>9} {:>8} {:>7} {:>12} {:>9} {:>10}",
                   "target",
                   "required",
                   "n_probe",
                   "K_doc",
                   "C_shortlist",
                   "recall",
                   "qps");
        std::string plan;
        for (const auto& target_choice : outcome.targets) {
            if (!target_choice.reachable) {
                print_line("{:>7.3f} {:>9.4f}   unreachable: {}",
                           target_choice.target,
                           target_choice.required,
                           target_choice.why);
                print_tagged("RESULT",
                             "target={target:g} required={required:g} unreachable=\"{why}\"",
                             "target"_a = target_choice.target,
                             "required"_a = target_choice.required,
                             "why"_a = target_choice.why);
                continue;
            }
            print_line("{:>7.3f} {:>9.4f} {:>8} {:>7} {:>12g} {:>9.4f} {:>10.1f}",
                       target_choice.target,
                       target_choice.required,
                       target_choice.nprobe,
                       target_choice.k_doc,
                       target_choice.c_shortlist,
                       target_choice.recall,
                       target_choice.qps);
            print_tagged("RESULT",
                         "target={target:g} required={required:g} nprobe={nprobe} k_doc={k_doc} "
                         "c_shortlist={c:g} recall={recall:.4f} qps={qps:.1f}",
                         "target"_a = target_choice.target,
                         "required"_a = target_choice.required,
                         "nprobe"_a = target_choice.nprobe,
                         "k_doc"_a = target_choice.k_doc,
                         "c"_a = target_choice.c_shortlist,
                         "recall"_a = target_choice.recall,
                         "qps"_a = target_choice.qps);
            plan += fmt::format("t{target:g} {nprobe} {k_doc} {c:g}\n",
                                "target"_a = target_choice.target,
                                "nprobe"_a = target_choice.nprobe,
                                "k_doc"_a = target_choice.k_doc,
                                "c"_a = target_choice.c_shortlist);
        }
        if (options.write) {
            const auto entry =
                api::tuning_entry_of(outcome, request, eng.threads(), search.lanes, search.kernels);
            if (!outcome.fitted && options.gamma != "auto")
                print_line("(tuning.json keeps its fitted gamma; this entry was tuned with {g:g})",
                           "g"_a = outcome.gamma);
            search::put_entry(outcome.file, entry);
            search::write_tuning(outcome.path, outcome.file);
            print_line("\nSettings written to {path} (mars_search --target T)",
                       "path"_a = outcome.path);
        }
        if (!options.out.empty()) {
            std::ofstream out(options.out);
            out << "# mars_tune: ID N_PROBE K_DOC C_SHORTLIST (mars_search --plan)\n" << plan;
            if (!out)
                throw std::runtime_error("cannot write " + options.out);
            print_line("\nPlan written to {out}", "out"_a = options.out);
        }
    } catch (const std::exception& error) {
        print_stderr("{error}", "error"_a = error.what());
        return 1;
    }
}
