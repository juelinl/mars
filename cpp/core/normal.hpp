#pragma once
#include <cmath>
#include <stdexcept>

namespace mars {
// The standard normal quantile of `probability` in (0, 1): Acklam's rational approximation (his
// coefficients a, b, c, d and intermediates q, r), refined by one Halley step on erfc. Throws std::invalid_argument outside (0, 1).
inline double normal_quantile(double probability) {
    if (!(probability > 0 && probability < 1))
        throw std::invalid_argument("normal quantile: probability must be in (0, 1)");
    static const double a[] = {-3.969683028665376e+01,
                               2.209460984245205e+02,
                               -2.759285104469687e+02,
                               1.383577518672690e+02,
                               -3.066479806614716e+01,
                               2.506628277459239e+00};
    static const double b[] = {-5.447609879822406e+01,
                               1.615858368580409e+02,
                               -1.556989798598866e+02,
                               6.680131188771972e+01,
                               -1.328068155288572e+01};
    static const double c[] = {-7.784894002430293e-03,
                               -3.223964580411365e-01,
                               -2.400758277161838e+00,
                               -2.549732539343734e+00,
                               4.374664141464968e+00,
                               2.938163982698783e+00};
    static const double d[] = {
        7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00};
    double quantile;
    if (probability < 0.02425) {
        const double q = std::sqrt(-2 * std::log(probability));
        quantile = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                   ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else if (probability > 1 - 0.02425) {
        const double q = std::sqrt(-2 * std::log(1 - probability));
        quantile = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
                   ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else {
        const double q = probability - 0.5, r = q * q;
        quantile = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
                   (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }
    const double cdf_error =
        0.5 * std::erfc(-quantile / std::sqrt(2.0)) - probability;  // the CDF's error at quantile
    const double halley_step = cdf_error * std::sqrt(2 * M_PI) * std::exp(quantile * quantile / 2);
    return quantile - halley_step / (1 + quantile * halley_step / 2);
}
}  // namespace mars
