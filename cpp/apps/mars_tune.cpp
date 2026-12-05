// mars_tune: the fastest search setting (n_probe, K_doc, C_shortlist) for each recall target, measured
// on training queries with their ground truth, in the placement and execution the index will serve
// with. See .agents/cli.md ("Tuning") and mars_tune --help.
//
//   mars_tune INDEX QUERIES GT [--targets LIST] [--margin M] [--repeats N] [--out FILE]
//             [--k N] [--tiers I,F,R] [--threads N] [--lanes N] [--kernels K] [--device D]
//             [--queries N] [--first Q] [--query-ids FILE]
//
// A setting qualifies for target T when its Recall@k on the training queries is at least
// T + min(margin, (1 - T) / 10). Recall depends only on the setting (and the placement), so every setting is run once
// and remembered; speed is the pass's measured throughput (queries per second).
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
#include "calibration.hpp"
#include "core/io.hpp"
#include "core/print.hpp"
#include "engine.hpp"
#include "search/corpus_shape.hpp"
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

// One search setting. C_shortlist is kept in millionths so settings compare exactly.
struct setting {
    size_t nprobe = 0, k_doc = 0;
    long c_millionths = 0;

    double c() const { return double(c_millionths) / 1e6; }

    auto key() const { return std::tie(nprobe, k_doc, c_millionths); }

    bool operator<(const setting& other) const { return key() < other.key(); }

    bool operator==(const setting& other) const { return key() == other.key(); }
};

long millionths(double value) {
    return std::lround(value * 1e6);
}

struct measurement {
    // On the sample (the first `sample` of the shuffled training queries): the recall, the
    // per-query recalls' sum, sum of squares and count, and the pass's throughput.
    double sample_recall = 0, sample_sum = 0, sample_squares = 0, sample_qps = 0;
    size_t sample_count = 0;
    // On every training query, once run: the recall, its standard error, and the throughput of
    // the remaining queries' pass, then of the finalists' full repeats.
    bool full = false;
    double recall = 0, se = 0;
    std::vector<double> qps;

    // The repeats' median when there are any, else the first.
    double speed() const {
        if (qps.size() == 1)
            return qps[0];
        std::vector<double> repeats(qps.begin() + 1, qps.end());
        std::sort(repeats.begin(), repeats.end());
        return repeats.size() % 2
                   ? repeats[repeats.size() / 2]
                   : (repeats[repeats.size() / 2 - 1] + repeats[repeats.size() / 2]) / 2;
    }
};

class tuner {
public:
    // `rows`: the training queries, shuffled here (seeded) so that the sample, their first
    // quarter (at least 200; all of them up to 400), represents them all.
    tuner(const tune_options& options,
          const engine& eng,
          const std::vector<float>& queries,
          size_t tokens,
          size_t dim,
          std::vector<size_t> rows,
          std::map<size_t, std::vector<size_t>> ground_truth)
        : options_(options), eng_(eng), ground_truth_(std::move(ground_truth)) {
        for (size_t query : rows)
            if (!ground_truth_.count(query) || ground_truth_[query].size() < options.search.k)
                throw std::invalid_argument(
                    fmt::format("the ground truth has fewer than {k} documents for query {q}",
                                "k"_a = options.search.k,
                                "q"_a = query));
        std::mt19937_64 random(1);
        for (size_t i = rows.size(); i > 1; --i)
            std::swap(rows[i - 1], rows[size_t(random() % i)]);
        sample_ = rows.size() <= 400 ? rows.size() : std::max<size_t>(200, rows.size() / 4);
        for (auto* batch : {&sample_batch_, &rest_batch_, &all_batch_}) {
            batch->queries = queries.data();
            batch->tokens = tokens;
            batch->dim = dim;
        }
        all_batch_.rows = rows;
        sample_batch_.rows.assign(rows.begin(), rows.begin() + long(sample_));
        rest_batch_.rows.assign(rows.begin() + long(sample_), rows.end());
        const auto& shape = eng.searcher().shape();
        max_nprobe_ = shape.num_leaves;
        max_k_doc_ = shape.num_docs;
        for (size_t i = 0;; ++i) {
            const auto nprobe =
                std::min(max_nprobe_, size_t(std::lround(std::pow(2.0, double(i) / 4))));
            if (grid_.empty() || nprobe != grid_.back())
                grid_.push_back(nprobe);
            if (nprobe == max_nprobe_)
                break;
        }
    }

    size_t max_nprobe() const { return max_nprobe_; }

    size_t max_k_doc() const { return max_k_doc_; }

    size_t sample_size() const { return sample_; }

    size_t passes() const { return passes_; }

    size_t full_passes() const { return full_passes_; }

    void set_gamma(double gamma) { gamma_ = gamma; }

    // One pass at `candidate` over a batch (measured, without rows).
    search::pass pass(const setting& candidate, const search::batch& batch) const {
        auto request = eng_.request(
            search::setting(options_.search.k, candidate.nprobe, candidate.k_doc, candidate.c()));
        request.settings.gamma = gamma_;
        return eng_.run(request, batch);
    }

    // An unmeasured pass over the sample (warms the caches).
    void warm(const setting& candidate) const { pass(candidate, sample_batch_); }

    // Fits gamma on the first `count` training queries, one at a time: every candidate of
    // n_probe 32 and K_doc 18 k (the paper's calibration setting) is reranked exactly
    // (calibration.hpp).
    gamma_fit fit(size_t count) const {
        search::batch batch = all_batch_;
        batch.rows.resize(std::min(count, batch.rows.size()));
        auto request = eng_.request(
            search::setting(options_.search.k,
                            std::min<size_t>(32, max_nprobe_),
                            std::min(max_k_doc_, std::max<size_t>(18 * options_.search.k, 600)),
                            0));
        request.settings.rerank_calibrate = true;
        request.settings.gamma = options_.search.gamma;
        const auto result = search::sequential(request, batch, eng_.team());
        std::vector<trace::rerank_calibration> traces;
        for (const auto& query : result.queries)
            traces.push_back(query.trace.calibration);
        return fit_gamma(traces, options_.search.k);
    }

    // The sample's measurement at `candidate` (run once).
    const measurement& sample(const setting& candidate, const char* stage) {
        auto& measured = seen_[candidate];
        if (measured.sample_count)
            return measured;
        const auto result = pass(candidate, sample_batch_);
        ++passes_;
        std::tie(measured.sample_sum, measured.sample_squares) = recall_sums(result, sample_batch_);
        measured.sample_count = sample_;
        measured.sample_recall = measured.sample_sum / double(sample_);
        measured.sample_qps = result.qps();
        if (sample_ == all_batch_.rows.size())
            set_full(measured, measured.sample_sum, measured.sample_squares, result.qps());
        log(stage,
            candidate,
            measured,
            measured.full ? "all" : "sample",
            measured.full ? measured.recall : measured.sample_recall,
            result.qps());
        return measured;
    }

    // The measurement at `candidate` over every training query (the sample, then the rest, run
    // once).
    const measurement& full(const setting& candidate, const char* stage) {
        sample(candidate, stage);
        auto& measured = seen_[candidate];
        if (measured.full)
            return measured;
        const auto result = pass(candidate, rest_batch_);
        ++passes_, ++full_passes_;
        const auto [sum, squares] = recall_sums(result, rest_batch_);
        set_full(
            measured, measured.sample_sum + sum, measured.sample_squares + squares, result.qps());
        log(stage, candidate, measured, "rest", measured.recall, result.qps());
        return measured;
    }

    // One more full pass at `candidate` (a finalist's repeat).
    void repeat(const setting& candidate, size_t repeat_index) {
        auto& measured = seen_.at(candidate);
        const auto result = pass(candidate, all_batch_);
        ++passes_, ++full_passes_;
        measured.qps.push_back(result.qps());
        print_tagged("TUNE",
                     "stage=repeat{r} nprobe={nprobe} k_doc={k_doc} c_shortlist={c:g} "
                     "qps={qps:.1f}",
                     "r"_a = repeat_index,
                     "nprobe"_a = candidate.nprobe,
                     "k_doc"_a = candidate.k_doc,
                     "c"_a = candidate.c(),
                     "qps"_a = result.qps());
    }

    const std::map<setting, measurement>& seen() const { return seen_; }

    measurement& at(const setting& candidate) { return seen_.at(candidate); }

    // Whether `candidate` reaches `required`. Without `exact`, on the sample's recall (the descent only
    // compares settings); with `exact`, on every training query, unless the sample predicts the
    // full recall more than 3 standard errors from `required`.
    bool reaches(const setting& candidate, double required, const char* stage, bool exact) {
        const auto& measured = sample(candidate, stage);
        if (measured.full)
            return measured.recall >= required;
        if (!exact)
            return measured.sample_recall >= required;
        if (const int decision = sample_decides(measured, required); decision >= 0)
            return decision == 1;
        return full(candidate, stage).recall >= required;
    }

    // n_probe values on the fine grid: 2^(i/4) rounded (steps of about 19%), from 1 to the number
    // of leaves. The coarse grid's powers of two are on it.
    const std::vector<size_t>& grid() const { return grid_; }

    // The smallest n_probe at which (k_doc, c_millionths) reaches `required` (recall grows with n_probe),
    // searched from `hint`: on the fine grid, from the grid points already decided for the pair,
    // steps of 1, 2, 4 .. grid points away from the hint and bisection; every target's search for
    // the pair shares the points. With `exact`, every decision runs all training queries and the
    // result is then bisected to the integer between the last grid point that falls short and the
    // first that reaches. 0 when the last grid point falls short.
    size_t minimal_nprobe(size_t k_doc,
                          long c_millionths,
                          double required,
                          size_t hint,
                          const char* stage,
                          bool exact) {
        auto reaches_at = [&](size_t nprobe) {
            return reaches({nprobe, k_doc, c_millionths}, required, stage, exact);
        };
        const long num_points = long(grid_.size());
        long lo = -1, hi = -1;  // grid indices: lo known to fall short, hi known to reach
        for (long i = 0; i < num_points; ++i)
            if (const auto it = seen_.find({grid_[size_t(i)], k_doc, c_millionths});
                it != seen_.end()) {
                const auto& measured = it->second;
                const int decision = measured.full            ? int(measured.recall >= required)
                                     : !measured.sample_count ? -1
                                     : exact                  ? sample_decides(measured, required)
                                             : int(measured.sample_recall >= required);
                if (decision == 1 && hi < 0)
                    hi = i;
                else if (decision == 0 && hi < 0)
                    lo = i;
            }
        long start = long(std::lower_bound(grid_.begin(), grid_.end(), hint) - grid_.begin());
        start = std::clamp(start, lo + 1, num_points - 1);
        if (hi < 0)
            for (long i = start, step = 1;; i = std::min(num_points - 1, i + step), step *= 2) {
                if (reaches_at(grid_[size_t(i)])) {
                    hi = i;
                    break;
                }
                lo = i;
                if (i == num_points - 1)
                    return 0;
            }
        for (long step = 1; lo < 0 && hi > 0; step *= 2) {
            const long i = std::max(0L, hi - step);
            (reaches_at(grid_[size_t(i)]) ? hi : lo) = i;
            if (i == 0)
                break;
        }
        while (hi - lo > 1) {
            const long i = lo + (hi - lo) / 2;
            (reaches_at(grid_[size_t(i)]) ? hi : lo) = i;
        }
        size_t top = grid_[size_t(hi)];
        if (exact)
            for (size_t bottom = lo < 0 ? 0 : grid_[size_t(lo)]; top - bottom > 1;) {
                const size_t nprobe = bottom + (top - bottom) / 2;
                (reaches_at(nprobe) ? top : bottom) = nprobe;
            }
        return top;
    }

private:
    // The sum and the sum of squares of a pass's per-query recalls.
    std::pair<double, double> recall_sums(const search::pass& result,
                                          const search::batch& batch) const {
        const size_t k = options_.search.k;
        double sum = 0, squares = 0;
        for (size_t i = 0; i < result.queries.size(); ++i) {
            const auto& truth = ground_truth_.at(batch.rows[i]);
            const std::unordered_set<size_t> top(truth.begin(), truth.begin() + long(k));
            const auto& ids = result.queries[i].ids;
            double hits = 0;
            for (size_t j = 0; j < std::min(k, ids.size()); ++j)
                hits += top.count(ids[j]);
            sum += hits / double(k);
            squares += (hits / double(k)) * (hits / double(k));
        }
        return {sum, squares};
    }

    // `measured` over every training query: the recall and its standard error from the per-query
    // sums.
    void set_full(measurement& measured, double sum, double squares, double qps) const {
        const double num_queries = double(all_batch_.rows.size());
        measured.recall = sum / num_queries;
        measured.se =
            num_queries > 1
                ? std::sqrt(
                      std::max(0.0, squares / num_queries - measured.recall * measured.recall) /
                      (num_queries - 1))
                : 0;
        measured.full = true;
        measured.qps.push_back(qps);
    }

    // 1 or 0 when the sample predicts that the full recall reaches `required` or falls short by
    // more than 3 standard errors of the prediction; -1 when it cannot tell.
    int sample_decides(const measurement& measured, double required) const {
        const double num_queries = double(all_batch_.rows.size()),
                     sample_fraction = double(measured.sample_count) / num_queries,
                     rest = num_queries - double(measured.sample_count);
        if (rest <= 0)
            return int(measured.sample_recall >= required);
        const double mean = measured.sample_recall,
                     variance = std::max(
                         0.0,
                         measured.sample_squares / double(measured.sample_count) - mean * mean),
                     se = (1 - sample_fraction) * std::sqrt(variance / rest);
        if (mean - 3 * se >= required)
            return 1;
        if (mean + 3 * se < required)
            return 0;
        return -1;
    }

    void log(const char* stage,
             const setting& candidate,
             const measurement& measured,
             const char* queries,
             double recall,
             double qps) const {
        print_tagged(
            "TUNE",
            "stage={stage} nprobe={nprobe} k_doc={k_doc} c_shortlist={c:g} "
            "queries={queries} recall={recall:.4f} se={se:.4f} qps={qps:.1f}",
            "stage"_a = stage,
            "nprobe"_a = candidate.nprobe,
            "k_doc"_a = candidate.k_doc,
            "c"_a = candidate.c(),
            "queries"_a = queries,
            "recall"_a = recall,
            "se"_a =
                measured.full
                    ? measured.se
                    : std::sqrt(std::max(0.0,
                                         measured.sample_squares / double(measured.sample_count) -
                                             measured.sample_recall * measured.sample_recall) /
                                double(std::max<size_t>(2, measured.sample_count) - 1)),
            "qps"_a = qps);
    }

    const tune_options& options_;
    const engine& eng_;
    std::map<size_t, std::vector<size_t>> ground_truth_;
    search::batch sample_batch_, rest_batch_, all_batch_;
    size_t sample_ = 0, passes_ = 0, full_passes_ = 0;
    std::map<setting, measurement> seen_;
    size_t max_nprobe_ = 0, max_k_doc_ = 0;
    std::vector<size_t> grid_;
    double gamma_ = 0.23;
};

// C_shortlist values: the coarse grid, and the fine grid the descent moves on.
const std::vector<long> kCoarseC = {900000, 950000, 990000};
const std::vector<long> kFineC = {
    800000, 850000, 900000, 925000, 950000, 962500, 975000, 982500, 990000};

struct choice {
    double target = 0, required = 0;
    bool reachable = false;
    std::string why;  // when unreachable
    setting best;
    double recall = 0, qps = 0;
};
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
        if (tokens != 32)
            throw std::invalid_argument("the leaf-owned scan needs 32-token queries");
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
        tuner tuning(options, eng, queries, tokens, dim, rows, std::move(ground_truth));

        // Gamma: given, the index's fitted one, or fitted now on up to 500 training queries.
        const std::string path = search::tuning_path(search.bundle);
        auto file = search::read_tuning(path);
        double gamma = 0;
        bool fitted = false;
        if (options.gamma == "fit" || (options.gamma == "auto" && !(file.gamma > 0))) {
            const auto fit = tuning.fit(500);
            gamma = fit.gamma;
            fitted = true;
            file.gamma = gamma;
            file.gamma_fit = describe(fit);
            print_tagged("GAMMA", "fitted: {fit}", "fit"_a = file.gamma_fit);
        } else {
            gamma = options.gamma == "auto" ? file.gamma : number("--gamma", options.gamma);
            print_tagged(
                "GAMMA",
                "{gamma:g} ({source})",
                "gamma"_a = gamma,
                "source"_a = options.gamma == "auto" ? "fitted earlier, " + path : "--gamma");
        }
        tuning.set_gamma(gamma);

        std::vector<choice> choices;
        double top_required = 0;
        for (double target : options.targets) {
            choice target_choice;
            target_choice.target = target;
            // The margin guards against the training recall's noise and the selection's luck,
            // both of which shrink as recall nears 1: at most a tenth of the misses T allows.
            target_choice.required = target + std::min(options.margin, (1 - target) / 10);
            target_choice.reachable = target_choice.required < 1 || target == 1;
            if (!target_choice.reachable)
                target_choice.why = "target + margin >= 1";
            else
                top_required = std::max(top_required, target_choice.required);
            choices.push_back(target_choice);
        }
        print_tagged("TUNE-START",
                     "queries={queries} k={k} tiers={tiers} threads={threads} lanes={lanes} "
                     "margin={margin:g} gamma={gamma:g} targets={targets} leaves={leaves} "
                     "documents={documents}",
                     "queries"_a = rows.size(),
                     "k"_a = search.k,
                     "tiers"_a = search.tiers(),
                     "threads"_a = eng.threads(),
                     "lanes"_a = search.lanes,
                     "margin"_a = options.margin,
                     "gamma"_a = gamma,
                     "targets"_a = fmt::join(options.targets, ","),
                     "leaves"_a = tuning.max_nprobe(),
                     "documents"_a = tuning.max_k_doc());

        // Grids. n_probe: powers of two from 8; K_doc: 5, 10, 20, 40 and 80 times k.
        std::vector<size_t> probes, k_docs;
        for (size_t nprobe = 8; nprobe <= std::min<size_t>(1024, tuning.max_nprobe()); nprobe *= 2)
            probes.push_back(nprobe);
        if (probes.empty())
            probes.push_back(tuning.max_nprobe());
        for (size_t multiple : {5, 10, 20, 40, 80})
            if (multiple * search.k <= tuning.max_k_doc())
                k_docs.push_back(multiple * search.k);
        if (k_docs.empty())
            k_docs.push_back(tuning.max_k_doc());

        // One unmeasured pass first: a fresh process's first queries are slow (cold caches,
        // first reads), and that cost belongs to no setting.
        tuning.warm({probes[probes.size() / 2], k_docs[k_docs.size() / 2], 950000});

        // Coarse, on the sample: for each (K_doc, C_shortlist), n_probe upward until the highest
        // required recall is reached, recall stops growing (< 0.002 per doubling), the grid ends,
        // or the setting runs more than 5% slower than the fastest one known to reach the highest
        // requirement: that one qualifies for every target, so nothing slower can win any.
        double fastest_top = 0;  // the highest qps among settings reaching `top`
        if (top_required > 0)
            for (size_t k_doc : k_docs)
                for (long c_millionths : kCoarseC) {
                    double previous = -1;
                    for (size_t nprobe : probes) {
                        const auto& measured =
                            tuning.sample({nprobe, k_doc, c_millionths}, "coarse");
                        if (measured.sample_recall >= top_required)
                            fastest_top = std::max(fastest_top, measured.sample_qps);
                        if (measured.sample_recall >= top_required ||
                            (previous >= 0 && measured.sample_recall - previous < 0.002) ||
                            measured.sample_qps < 0.95 * fastest_top)
                            break;
                        previous = measured.sample_recall;
                    }
                }

        // Fine, per target: from the fastest coarse pair (K_doc, C_shortlist) that reaches the
        // target on the sample, and the next one if it is within 10% of it, a coordinate descent
        // over K_doc (x 2^(+-1/4)) and C_shortlist (the next value of the fine grid either way),
        // each pair at its smallest n_probe on the fine grid; a move must be more than 2% faster
        // (on the sample), at most 3 rounds, every decision on the sample. The ends within 5% of
        // the fastest then get their n_probe exactly, on every training query.
        const auto& fine_values = kFineC;
        std::vector<std::vector<setting>> finalists(choices.size());
        for (size_t target_index = 0; target_index < choices.size(); ++target_index) {
            auto& target_choice = choices[target_index];
            if (!target_choice.reachable)
                continue;
            std::vector<std::pair<double, setting>> coarse;
            for (const auto& [candidate, measured] : tuning.seen())
                if (measured.sample_count && measured.sample_recall >= target_choice.required)
                    coarse.emplace_back(measured.sample_qps, candidate);
            std::sort(coarse.begin(), coarse.end(), [](const auto& left, const auto& right) {
                return left.first > right.first;
            });
            std::set<std::pair<size_t, long>> starts, visited;  // visited: descents' pairs
            std::vector<setting> ends;                          // where the descents end
            for (const auto& [qps, candidate] : coarse) {
                if (starts.size() == 2 || qps < 0.9 * coarse.front().first)
                    break;
                if (!starts.insert({candidate.k_doc, candidate.c_millionths}).second ||
                    visited.count({candidate.k_doc, candidate.c_millionths}))
                    continue;
                const size_t start_nprobe = tuning.minimal_nprobe(candidate.k_doc,
                                                                  candidate.c_millionths,
                                                                  target_choice.required,
                                                                  candidate.nprobe,
                                                                  "fine",
                                                                  false);
                if (!start_nprobe)
                    continue;
                setting current{start_nprobe, candidate.k_doc, candidate.c_millionths};
                for (int round = 0; round < 3; ++round) {
                    visited.insert({current.k_doc, current.c_millionths});
                    std::vector<std::pair<size_t, long>> moves;
                    // K_doc on the lattice 5k x 2^(j/4), which holds the coarse values.
                    const double exponent =
                        std::round(4 * std::log2(double(current.k_doc) / double(5 * search.k)));
                    for (double step : {-1.0, 1.0}) {
                        const auto next_k_doc = size_t(std::lround(
                            double(5 * search.k) * std::pow(2.0, (exponent + step) / 4)));
                        if (next_k_doc >= search.k && next_k_doc <= tuning.max_k_doc() &&
                            next_k_doc != current.k_doc)
                            moves.emplace_back(next_k_doc, current.c_millionths);
                    }
                    const auto at = std::lower_bound(
                        fine_values.begin(), fine_values.end(), current.c_millionths);
                    if (at != fine_values.begin())
                        moves.emplace_back(current.k_doc, *(at - 1));
                    if (at != fine_values.end() && *at == current.c_millionths &&
                        at + 1 != fine_values.end())
                        moves.emplace_back(current.k_doc, *(at + 1));
                    else if (at != fine_values.end() && *at != current.c_millionths)
                        moves.emplace_back(current.k_doc, *at);
                    setting best = current;
                    double best_qps = tuning.at(current).sample_qps * 1.02;
                    for (const auto& [next_k_doc, next_c] : moves) {
                        const size_t nprobe = tuning.minimal_nprobe(next_k_doc,
                                                                    next_c,
                                                                    target_choice.required,
                                                                    current.nprobe,
                                                                    "fine",
                                                                    false);
                        if (!nprobe)
                            continue;
                        const setting moved{nprobe, next_k_doc, next_c};
                        if (tuning.at(moved).sample_qps > best_qps)
                            best = moved, best_qps = tuning.at(moved).sample_qps;
                    }
                    if (best == current)
                        break;
                    current = best;
                }
                visited.insert({current.k_doc, current.c_millionths});
                if (std::find(ends.begin(), ends.end(), current) == ends.end())
                    ends.push_back(current);
            }
            // The ends within 5% of the fastest (on the sample) get their exact n_probe.
            double fastest = 0;
            for (const auto& end_setting : ends)
                fastest = std::max(fastest, tuning.at(end_setting).sample_qps);
            for (auto end_setting : ends) {
                if (tuning.at(end_setting).sample_qps < 0.95 * fastest)
                    continue;
                end_setting.nprobe = tuning.minimal_nprobe(end_setting.k_doc,
                                                           end_setting.c_millionths,
                                                           target_choice.required,
                                                           end_setting.nprobe,
                                                           "exact",
                                                           true);
                if (end_setting.nprobe && std::find(finalists[target_index].begin(),
                                                    finalists[target_index].end(),
                                                    end_setting) == finalists[target_index].end())
                    finalists[target_index].push_back(end_setting);
            }
            if (finalists[target_index].empty()) {
                target_choice.reachable = false;
                target_choice.why = "not reached on the grid";
            }
        }

        // Targets whose two finalists are within 5% of each other: both measured again
        // --repeats times on every training query, interleaved (each round runs every such
        // finalist once) so that slow drift affects them alike; the median decides.
        std::vector<setting> close;
        for (const auto& target_finalists : finalists)
            if (target_finalists.size() == 2) {
                const double first_qps = tuning.at(target_finalists[0]).qps[0],
                             second_qps = tuning.at(target_finalists[1]).qps[0];
                if (std::max(first_qps, second_qps) < 1.05 * std::min(first_qps, second_qps))
                    for (const auto& candidate : target_finalists)
                        if (std::find(close.begin(), close.end(), candidate) == close.end())
                            close.push_back(candidate);
            }
        for (size_t repeat = 0; repeat < options.repeats; ++repeat)
            for (const auto& candidate : close)
                tuning.repeat(candidate, repeat + 1);
        for (size_t target_index = 0; target_index < choices.size(); ++target_index) {
            auto& target_choice = choices[target_index];
            for (const auto& candidate : finalists[target_index])
                if (tuning.at(candidate).speed() > target_choice.qps)
                    target_choice.best = candidate,
                    target_choice.qps = tuning.at(candidate).speed(),
                    target_choice.recall = tuning.at(candidate).recall;
        }

        const double minutes =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() / 60;
        print_line(
            "\nTuned on {queries} queries, Recall@{k}, tiers {tiers}, {threads} threads in "
            "{lanes} lanes, margin min({margin:g}, (1 - T) / 10): {settings} settings, {passes} "
            "passes ({full} over the rest or all of the queries; sample {sample}), "
            "{minutes:.1f} min\n",
            "queries"_a = rows.size(),
            "k"_a = search.k,
            "tiers"_a = search.tiers(),
            "threads"_a = eng.threads(),
            "lanes"_a = search.lanes,
            "margin"_a = options.margin,
            "settings"_a = tuning.seen().size(),
            "passes"_a = tuning.passes(),
            "full"_a = tuning.full_passes(),
            "sample"_a = tuning.sample_size(),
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
        for (const auto& target_choice : choices) {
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
                       target_choice.best.nprobe,
                       target_choice.best.k_doc,
                       target_choice.best.c(),
                       target_choice.recall,
                       target_choice.qps);
            print_tagged("RESULT",
                         "target={target:g} required={required:g} nprobe={nprobe} k_doc={k_doc} "
                         "c_shortlist={c:g} recall={recall:.4f} qps={qps:.1f}",
                         "target"_a = target_choice.target,
                         "required"_a = target_choice.required,
                         "nprobe"_a = target_choice.best.nprobe,
                         "k_doc"_a = target_choice.best.k_doc,
                         "c"_a = target_choice.best.c(),
                         "recall"_a = target_choice.recall,
                         "qps"_a = target_choice.qps);
            plan += fmt::format("t{target:g} {nprobe} {k_doc} {c:g}\n",
                                "target"_a = target_choice.target,
                                "nprobe"_a = target_choice.best.nprobe,
                                "k_doc"_a = target_choice.best.k_doc,
                                "c"_a = target_choice.best.c());
        }
        if (options.write) {
            search::tuning_entry entry;
            entry.tiers = search.tiers();
            entry.k = search.k;
            entry.gamma = gamma;
            entry.margin = options.margin;
            entry.queries = rows.size();
            entry.threads = eng.threads();
            entry.lanes = search.lanes;
            entry.kernels = search.kernels;
            for (const auto& target_choice : choices)
                if (target_choice.reachable)
                    entry.settings.push_back({target_choice.target,
                                              target_choice.required,
                                              target_choice.best.nprobe,
                                              target_choice.best.k_doc,
                                              target_choice.best.c(),
                                              target_choice.recall,
                                              target_choice.qps});
            if (!fitted && options.gamma != "auto")
                print_line("(tuning.json keeps its fitted gamma; this entry was tuned with {g:g})",
                           "g"_a = gamma);
            search::put_entry(file, entry);
            search::write_tuning(path, file);
            print_line("\nSettings written to {path} (mars_search --target T)", "path"_a = path);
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
