#pragma once
// RaBitQ ex-code scale search: choose t maximizing the cosine between |x| and the level vector
// o(t) + 0.5, o_d(t) = min(floor(t a_d + eps), 2^B - 1), with a = |x| / ||x||. score(t) changes
// only where some dimension steps up a level (t = k / a_d), so the optimum is a crossing point.
//   heap:   quantization.cpp's best_rescale_factor visits the crossings in order with a
//           priority queue.
//   sorted: the same crossings generated, sorted and summed in order. Each crossing adds a_d to
//           the dot product and 2k to the squared norm whatever the visit order: same answer.
//   grid:   scores G evenly spaced scales, then runs the sorted sweep around the best one.
//           Approximate: the codes can differ.
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace mars::rescale {
constexpr double kEps = 1e-5;

// Search range of the heap sweep: (t_hi * tight_start(bits), t_hi].
inline double tight_start(size_t bits) {
    static constexpr double start[9] = {0, 0.15, 0.20, 0.52, 0.59, 0.71, 0.75, 0.77, 0.81};
    return start[bits];
}

// The heap sweep's search range [t_lo, t_hi] for a = |x| / ||x||.
inline void range(const float* a, size_t dim, size_t bits, double& t_lo, double& t_hi) {
    const double max_a = *std::max_element(a, a + dim);
    t_hi = double(((1 << bits) - 1) + 10) / max_a;
    t_lo = t_hi * float(tight_start(bits));  // the heap sweep's table is float
}

// The cosine between the unit vector a and the level vector o(t) + 0.5.
inline double score_at(const float* a, size_t dim, size_t bits, double t) {
    const int top = (1 << bits) - 1;
    double num = 0, den = 0;
    for (size_t d = 0; d < dim; ++d) {
        const int o = std::min(int(t * a[d] + kEps), top);
        num += (o + 0.5) * a[d];
        den += (o + 0.5) * (o + 0.5);
    }
    return num / std::sqrt(den);
}

// Sorts events by (t, packed), as std::sort would, in expected linear time: a counting sort into
// buckets by a monotone map of t (equal t share a bucket, a larger t never lands in an earlier
// one), then an insertion sort within each bucket. The order, and so every score, is unchanged.
inline void sort_events(std::vector<std::pair<double, uint32_t>>& events,
                        double t_lo,
                        double t_hi) {
    const size_t m = events.size();
    if (m < 64) {
        std::sort(events.begin(), events.end());
        return;
    }
    thread_local std::vector<uint32_t> count;
    thread_local std::vector<std::pair<double, uint32_t>> sorted;
    const size_t buckets = m;
    const double scale = double(buckets) / (t_hi - t_lo);
    auto bucket = [&](double t) {
        const double b = (t - t_lo) * scale;
        return b <= 0 ? size_t(0) : std::min(size_t(b), buckets - 1);
    };
    count.assign(buckets + 1, 0);
    for (const auto& e : events)
        ++count[bucket(e.first) + 1];
    for (size_t b = 0; b < buckets; ++b)
        count[b + 1] += count[b];
    sorted.resize(m);
    for (const auto& e : events)
        sorted[count[bucket(e.first)]++] = e;
    // count[b] is now the end of bucket b: insertion sort each bucket.
    size_t begin = 0;
    for (size_t b = 0; b < buckets; ++b) {
        const size_t end = count[b];
        for (size_t i = begin + 1; i < end; ++i) {
            const auto e = sorted[i];
            size_t j = i;
            for (; j > begin && e < sorted[j - 1]; --j)
                sorted[j] = sorted[j - 1];
            sorted[j] = e;
        }
        begin = end;
    }
    events.swap(sorted);
}

// The best crossing after t_lo, visiting the heap sweep's events: each dimension's next level
// after t_lo, then its further levels up to 2^B - 1 below t_hi. `events` is scratch holding
// (t, dimension << 9 | level). Returns 0 if there is no crossing.
inline double sorted_sweep(const float* a,
                           size_t dim,
                           size_t bits,
                           double t_lo,
                           double t_hi,
                           std::vector<std::pair<double, uint32_t>>& events) {
    const int top = (1 << bits) - 1;
    // Accumulated in the heap sweep's order so the scores match bit for bit.
    double num = 0, den = double(dim) * 0.25;
    events.clear();
    for (size_t d = 0; d < dim; ++d) {
        const int o = int(t_lo * a[d] + kEps);
        num += (o + 0.5) * a[d];
        den += o * o + o;
        events.push_back({double(o + 1) / a[d], uint32_t(d) << 9 | uint32_t(o + 1)});
        for (int k = o + 2; k <= top; ++k) {
            const double t = double(k) / a[d];
            if (t >= t_hi)
                break;
            events.push_back({t, uint32_t(d) << 9 | uint32_t(k)});
        }
    }
    sort_events(events, t_lo, t_hi);
    double best = 0, best_t = 0, best_sq = 0;
    for (const auto& [t, packed] : events) {
        num += a[packed >> 9];
        den += 2.0 * double(packed & 511);  // (k+0.5)^2 - (k-0.5)^2
        // num >= 0, so num / sqrt(den) > best needs num^2 > best^2 den. Skip the exact score
        // only when it falls short by far more than rounding error, so the winner and every
        // code are unchanged.
        if (num * num < best_sq * den * (1 - 1e-9))
            continue;
        const double s = num / std::sqrt(den);
        if (s > best) {
            best = s;
            best_t = t;
            best_sq = best * best;
        }
    }
    return best_t;
}

// The "sorted" setting: the exact sweep over the whole range.
inline double sorted(const float* a,
                     size_t dim,
                     size_t bits,
                     std::vector<std::pair<double, uint32_t>>& events) {
    double t_lo, t_hi;
    range(a, dim, bits, t_lo, t_hi);
    return sorted_sweep(a, dim, bits, t_lo, t_hi, events);
}

// out[g] = score_at(a, dim, bits, t_lo + step * g) for g in [0, count), eight scales at a time.
// Each lane accumulates over the dimensions in score_at's order with the fused multiply-adds
// the compiler builds score_at from (-march=native contracts them), so every score equals
// score_at's bit for bit. tests/rescale_test.cpp checks the scores and the codes.
inline void grid_scores(
    const float* a, size_t dim, size_t bits, double t_lo, double step, size_t count, double* out) {
    constexpr size_t lanes = 8;
    const __m256i top = _mm256_set1_epi32((1 << bits) - 1);
    const __m512d eps = _mm512_set1_pd(kEps), half = _mm512_set1_pd(0.5);
    for (size_t g0 = 0; g0 < count; g0 += lanes) {
        alignas(64) double t[lanes], num[lanes], den[lanes];
        for (size_t l = 0; l < lanes; ++l)
            t[l] = t_lo + step * double(g0 + l);
        const __m512d tv = _mm512_load_pd(t);
        __m512d nv = _mm512_setzero_pd(), dv = _mm512_setzero_pd();
        for (size_t d = 0; d < dim; ++d) {
            const __m512d ad = _mm512_set1_pd(double(a[d]));
            const __m256i o =
                _mm256_min_epi32(_mm512_cvttpd_epi32(_mm512_fmadd_pd(tv, ad, eps)), top);
            const __m512d h = _mm512_add_pd(_mm512_cvtepi32_pd(o), half);
            nv = _mm512_fmadd_pd(h, ad, nv);
            dv = _mm512_fmadd_pd(h, h, dv);
        }
        _mm512_store_pd(num, nv);
        _mm512_store_pd(den, dv);
        for (size_t l = 0; l < lanes && g0 + l < count; ++l)
            out[g0 + l] = num[l] / std::sqrt(den[l]);
    }
}

// A grid of `cells` cells over the heap sweep's range, then the exact sweep over `window` cells
// on either side of the best grid point (none if window is 0).
inline double grid(const float* a,
                   size_t dim,
                   size_t bits,
                   size_t cells,
                   size_t window,
                   std::vector<std::pair<double, uint32_t>>& events) {
    double t_lo, t_hi;
    range(a, dim, bits, t_lo, t_hi);
    const double step = (t_hi - t_lo) / double(cells);
    double best = -1, best_t = t_lo;
    size_t best_g = 0;
    thread_local std::vector<double> scores;
    scores.resize(cells + 1);
    grid_scores(a, dim, bits, t_lo, step, cells + 1, scores.data());
    for (size_t g = 0; g <= cells; ++g) {
        const double t = t_lo + step * double(g);
        const double s = scores[g];
        if (s > best) {
            best = s;
            best_t = t;
            best_g = g;
        }
    }
    if (!window)
        return best_t;
    const double lo = t_lo + step * (double(best_g) - double(window));
    const double hi = t_lo + step * (double(best_g) + double(window));
    const double t = sorted_sweep(a, dim, bits, std::max(lo, t_lo), std::min(hi, t_hi), events);
    return t > 0 ? t : best_t;
}

// The "grid" setting: 16 cells up to 4 bits, 64 above. Below 3 bits the exact sweep is cheap
// and a coarse grid often misses the optimum (the score is multimodal), so the exact sweep runs
// instead. The grid assumes near-Gaussian coordinates, as the index's random rotation produces;
// on heavy-tailed or sparse inputs it loses some cosine.
inline double grid_default(const float* a,
                           size_t dim,
                           size_t bits,
                           std::vector<std::pair<double, uint32_t>>& events) {
    if (bits < 3)
        return sorted(a, dim, bits, events);
    return grid(a, dim, bits, bits <= 4 ? 16 : 64, 2, events);
}

// Magnitude codes for a chosen scale (before quantize_ex's negative-dimension flip).
inline void codes_at(const float* a, size_t dim, size_t bits, double t, uint8_t* out) {
    const int top = (1 << bits) - 1;
    for (size_t d = 0; d < dim; ++d)
        out[d] = uint8_t(std::min(int(t * a[d] + kEps), top));
}
}  // namespace mars::rescale
