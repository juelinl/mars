// The tuner (api/tuner.hpp).
#include "api/tuner.hpp"
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <algorithm>
#include <cmath>
#include <map>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>
#include "api/calibration.hpp"
#include "api/engine.hpp"
#include "core/log.hpp"
#include "search/corpus_shape.hpp"

using namespace fmt::literals;

namespace mars::api {
namespace {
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
    tuner(const tune_request& options,
          const engine& eng,
          const float* queries,
          size_t tokens,
          size_t dim,
          std::vector<size_t> rows,
          std::map<size_t, std::vector<size_t>> ground_truth)
        : options_(options), eng_(eng), ground_truth_(std::move(ground_truth)) {
        for (size_t query : rows)
            if (!ground_truth_.count(query) || ground_truth_[query].size() < options.k)
                throw std::invalid_argument(
                    fmt::format("the ground truth has fewer than {k} documents for query {q}",
                                "k"_a = options.k,
                                "q"_a = query));
        std::mt19937_64 random(1);
        for (size_t i = rows.size(); i > 1; --i)
            std::swap(rows[i - 1], rows[size_t(random() % i)]);
        sample_ = rows.size() <= 400 ? rows.size() : std::max<size_t>(200, rows.size() / 4);
        for (auto* batch : {&sample_batch_, &rest_batch_, &all_batch_}) {
            batch->queries = queries;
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
            search::setting(options_.k, candidate.nprobe, candidate.k_doc, candidate.c()));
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
            search::setting(options_.k,
                            std::min<size_t>(32, max_nprobe_),
                            std::min(max_k_doc_, std::max<size_t>(18 * options_.k, 600)),
                            0));
        request.settings.rerank_calibrate = true;
        const auto result = search::sequential(request, batch, eng_.team());
        std::vector<trace::rerank_calibration> traces;
        for (const auto& query : result.queries)
            traces.push_back(query.trace.calibration);
        return fit_gamma(traces, options_.k);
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
        log_info(
            "[TUNE] stage=repeat{r} nprobe={nprobe} k_doc={k_doc} c_shortlist={c:g} "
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
        const size_t k = options_.k;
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
        log_info(
            "[TUNE] stage={stage} nprobe={nprobe} k_doc={k_doc} c_shortlist={c:g} "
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

    const tune_request& options_;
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

tune_outcome tune(const engine& eng,
                  const std::string& index_path,
                  const float* queries,
                  size_t dim,
                  std::vector<size_t> rows,
                  std::map<size_t, std::vector<size_t>> ground_truth,
                  const tune_request& options) {
    tuner tuning(options, eng, queries, options.query_tokens, dim, rows, std::move(ground_truth));

    // Gamma: given, the index's fitted one, or fitted now on up to 500 training queries.
    const std::string path = search::tuning_path(index_path);
    auto file = search::read_tuning(path);
    double gamma = 0;
    bool fitted = false;
    if (options.gamma == "fit" || (options.gamma == "auto" && !(file.gamma > 0))) {
        const auto fit = tuning.fit(500);
        gamma = fit.gamma;
        fitted = true;
        file.gamma = gamma;
        file.gamma_fit = describe(fit);
        log_info("[GAMMA] fitted: {fit}", "fit"_a = file.gamma_fit);
    } else {
        gamma = options.gamma == "auto" ? file.gamma : std::stod(options.gamma);
        log_info("[GAMMA] {gamma:g} ({source})",
                 "gamma"_a = gamma,
                 "source"_a =
                     options.gamma == "auto" ? "fitted earlier, " + path : options.gamma_source);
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
    log_info(
        "[TUNE-START] queries={queries} k={k} tiers={tiers} threads={threads} lanes={lanes} "
        "margin={margin:g} gamma={gamma:g} targets={targets} leaves={leaves} "
        "documents={documents}",
        "queries"_a = rows.size(),
        "k"_a = options.k,
        "tiers"_a = options.tiers,
        "threads"_a = eng.threads(),
        "lanes"_a = eng.lanes(),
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
        if (multiple * options.k <= tuning.max_k_doc())
            k_docs.push_back(multiple * options.k);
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
                    const auto& measured = tuning.sample({nprobe, k_doc, c_millionths}, "coarse");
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
                    std::round(4 * std::log2(double(current.k_doc) / double(5 * options.k)));
                for (double step : {-1.0, 1.0}) {
                    const auto next_k_doc = size_t(
                        std::lround(double(5 * options.k) * std::pow(2.0, (exponent + step) / 4)));
                    if (next_k_doc >= options.k && next_k_doc <= tuning.max_k_doc() &&
                        next_k_doc != current.k_doc)
                        moves.emplace_back(next_k_doc, current.c_millionths);
                }
                const auto at =
                    std::lower_bound(fine_values.begin(), fine_values.end(), current.c_millionths);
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
                    const size_t nprobe = tuning.minimal_nprobe(
                        next_k_doc, next_c, target_choice.required, current.nprobe, "fine", false);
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
                target_choice.best = candidate, target_choice.qps = tuning.at(candidate).speed(),
                target_choice.recall = tuning.at(candidate).recall;
    }

    tune_outcome outcome;
    outcome.gamma = gamma;
    outcome.fitted = fitted;
    outcome.path = path;
    outcome.file = std::move(file);
    for (const auto& target_choice : choices)
        outcome.targets.push_back({target_choice.target,
                                   target_choice.required,
                                   target_choice.reachable,
                                   target_choice.why,
                                   target_choice.best.nprobe,
                                   target_choice.best.k_doc,
                                   target_choice.best.c(),
                                   target_choice.recall,
                                   target_choice.qps});
    outcome.queries = rows.size();
    outcome.settings = tuning.seen().size();
    outcome.passes = tuning.passes();
    outcome.full_passes = tuning.full_passes();
    outcome.sample = tuning.sample_size();
    return outcome;
}

search::tuning_entry tuning_entry_of(const tune_outcome& outcome,
                                     const tune_request& options,
                                     size_t threads,
                                     size_t lanes,
                                     const std::string& kernels) {
    search::tuning_entry entry;
    entry.tiers = options.tiers;
    entry.k = options.k;
    entry.query_tokens = options.query_tokens;
    entry.gamma = outcome.gamma;
    entry.margin = options.margin;
    entry.queries = outcome.queries;
    entry.threads = threads;
    entry.lanes = lanes;
    entry.kernels = kernels;
    for (const auto& target : outcome.targets)
        if (target.reachable)
            entry.settings.push_back({target.target,
                                      target.required,
                                      target.nprobe,
                                      target.k_doc,
                                      target.c_shortlist,
                                      target.recall,
                                      target.qps});
    return entry;
}
}  // namespace mars::api
