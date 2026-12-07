// Fitting the adaptive shortlist's gamma (apps/calibration.hpp).
#include "api/calibration.hpp"
#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <tuple>
#include <utility>

using namespace fmt::literals;

namespace mars::api {
namespace {
double mean(const std::vector<float>& values) {
    double total = 0;
    for (float value : values)
        total += value;
    return values.empty() ? 0.0 : total / double(values.size());
}

std::pair<double, double> mean_sd(const std::vector<double>& values) {
    double mean = 0, squares = 0;
    for (double value : values)
        mean += value;
    mean /= double(std::max<size_t>(values.size(), 1));
    for (double value : values)
        squares += (value - mean) * (value - mean);
    return {mean, std::sqrt(squares / double(std::max<size_t>(values.size(), 1)))};
}

void quantiles(std::vector<double> values, bool absolute, double (&out)[3]) {
    for (auto& value : values)
        value = absolute ? std::abs(value) : value;
    std::sort(values.begin(), values.end());
    const double levels[3] = {0.95, 0.99, 0.999};
    for (int i = 0; i < 3; ++i)
        out[i] =
            values.empty()
                ? 0.0
                : values[std::min(values.size() - 1, size_t(levels[i] * double(values.size())))];
}
}  // namespace

gamma_fit fit_gamma(const std::vector<trace::rerank_calibration>& queries, size_t k) {
    gamma_fit fit;
    fit.queries = queries.size();
    fit.fit_queries = fit.queries / 2;
    fit.check_queries = fit.queries - fit.fit_queries;
    if (fit.fit_queries < 10)
        throw std::invalid_argument("fitting gamma needs at least 20 queries");
    // The slope a of S on R within queries (each query has its own intercept).
    double cross_sum = 0, spread_sum = 0;
    for (size_t query = 0; query < fit.fit_queries; ++query) {
        const auto& calibration = queries[query];
        const double mean_one_bit = mean(calibration.one_bit_scores),
                     mean_exact = mean(calibration.exact_scores);
        for (size_t j = 0; j < calibration.one_bit_scores.size(); ++j)
            cross_sum += (calibration.one_bit_scores[j] - mean_one_bit) *
                         (calibration.exact_scores[j] - mean_exact),
                spread_sum += (calibration.one_bit_scores[j] - mean_one_bit) *
                              (calibration.one_bit_scores[j] - mean_one_bit);
    }
    if (!(spread_sum > 0))
        throw std::runtime_error("fitting gamma: no spread in the one-bit scores");
    fit.slope = cross_sum / spread_sum;
    // Residuals e = S - a R, centred per query.
    auto residuals = [&](const trace::rerank_calibration& calibration) {
        std::vector<double> errors(calibration.one_bit_scores.size());
        double error_mean = 0;
        for (size_t j = 0; j < errors.size(); ++j)
            error_mean += errors[j] =
                calibration.exact_scores[j] - fit.slope * calibration.one_bit_scores[j];
        for (auto& error : errors)
            error -= errors.empty() ? 0 : error_mean / double(errors.size());
        return errors;
    };
    // s0^2 = mean e^2 / V.
    double sum = 0;
    size_t count = 0;
    for (size_t query = 0; query < fit.fit_queries; ++query) {
        const auto errors = residuals(queries[query]);
        for (size_t j = 0; j < errors.size(); ++j)
            if (queries[query].variances[j] > 0)
                sum += errors[j] * errors[j] / queries[query].variances[j], ++count;
    }
    fit.error_scale = std::sqrt(sum / double(std::max<size_t>(count, 1)));
    fit.gamma = fit.error_scale / fit.slope;
    // The check on the second half.
    std::vector<double> standardized, kth_gaps;
    for (size_t query = fit.fit_queries; query < fit.queries; ++query) {
        const auto& calibration = queries[query];
        const auto errors = residuals(calibration);
        for (size_t j = 0; j < errors.size(); ++j)
            if (calibration.variances[j] > 0)
                standardized.push_back(errors[j] /
                                       (fit.error_scale * std::sqrt(calibration.variances[j])));
        if (errors.size() > k)
            for (size_t j = k; j < errors.size(); ++j)
                kth_gaps.push_back((errors[j] - errors[k - 1]) /
                                   (fit.error_scale * std::sqrt(calibration.variances[j] +
                                                                calibration.variances[k - 1])));
    }
    std::tie(fit.standardized_error_mean, fit.standardized_error_sd) = mean_sd(standardized);
    std::tie(fit.kth_gap_mean, fit.kth_gap_sd) = mean_sd(kth_gaps);
    quantiles(standardized, true, fit.standardized_error_quantiles);
    quantiles(kth_gaps, false, fit.kth_gap_quantiles);
    return fit;
}

std::string describe(const gamma_fit& fit) {
    return fmt::format(
        "queries={queries} fit={fit} check={check} slope={slope:g} s0={s0:g} gamma={gamma:g} | "
        "check: sd {z_sd:.3g} mean {z_mean:.3g} |z| q95/q99/q99.9 {z0:.3g}/{z1:.3g}/{z2:.3g} "
        "(normal 1.96/2.58/3.29); vs k-th: sd {d_sd:.3g} mean {d_mean:.3g} q95/q99/q99.9 "
        "{d0:.3g}/{d1:.3g}/{d2:.3g} (normal 1.64/2.33/3.09)",
        "queries"_a = fit.queries,
        "fit"_a = fit.fit_queries,
        "check"_a = fit.check_queries,
        "slope"_a = fit.slope,
        "s0"_a = fit.error_scale,
        "gamma"_a = fit.gamma,
        "z_sd"_a = fit.standardized_error_sd,
        "z_mean"_a = fit.standardized_error_mean,
        "z0"_a = fit.standardized_error_quantiles[0],
        "z1"_a = fit.standardized_error_quantiles[1],
        "z2"_a = fit.standardized_error_quantiles[2],
        "d_sd"_a = fit.kth_gap_sd,
        "d_mean"_a = fit.kth_gap_mean,
        "d0"_a = fit.kth_gap_quantiles[0],
        "d1"_a = fit.kth_gap_quantiles[1],
        "d2"_a = fit.kth_gap_quantiles[2]);
}
}  // namespace mars::api
