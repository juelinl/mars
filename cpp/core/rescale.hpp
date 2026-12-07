#pragma once
// RaBitQ ex-code scale search: choose the scale t maximizing the cosine between |x| and the level
// vector o(t) + 0.5, o_d(t) = min(floor(t a_d + eps), 2^B - 1), with a = |x| / ||x||. score(t)
// changes only where some dimension steps up a level (t = k / a_d), so the optimum is a crossing
// point. In the code, a is unit_magnitudes, t scale, o_d level and B bits.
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

// Search range of the heap sweep: (scale_high * tight_start(bits), scale_high].
inline double tight_start(size_t bits) {
    static constexpr double kStart[9] = {0, 0.15, 0.20, 0.52, 0.59, 0.71, 0.75, 0.77, 0.81};
    return kStart[bits];
}

// The heap sweep's search range [scale_low, scale_high] for a = |x| / ||x||.
inline void range(
    const float* unit_magnitudes, size_t dim, size_t bits, double& scale_low, double& scale_high) {
    const double max_magnitude = *std::max_element(unit_magnitudes, unit_magnitudes + dim);
    scale_high = double(((1 << bits) - 1) + 10) / max_magnitude;
    scale_low = scale_high * float(tight_start(bits));  // the heap sweep's table is float
}

// The cosine between the unit vector a and the level vector o(t) + 0.5.
inline double score_at(const float* unit_magnitudes, size_t dim, size_t bits, double scale) {
    const int top = (1 << bits) - 1;
    double dot = 0, norm_squared = 0;
    for (size_t d = 0; d < dim; ++d) {
        const int level = std::min(int(scale * unit_magnitudes[d] + kEps), top);
        dot += (level + 0.5) * unit_magnitudes[d];
        norm_squared += (level + 0.5) * (level + 0.5);
    }
    return dot / std::sqrt(norm_squared);
}

// Sorts events by (t, packed), as std::sort would, in expected linear time: a counting sort into
// buckets by a monotone map of t (equal t share a bucket, a larger t never lands in an earlier
// one), then an insertion sort within each bucket. The order, and so every score, is unchanged.
inline void sort_events(std::vector<std::pair<double, uint32_t>>& events,
                        double scale_low,
                        double scale_high) {
    const size_t num_events = events.size();
    if (num_events < 64) {
        std::sort(events.begin(), events.end());
        return;
    }
    thread_local std::vector<uint32_t> count;
    thread_local std::vector<std::pair<double, uint32_t>> sorted;
    const size_t buckets = num_events;
    const double buckets_per_unit = double(buckets) / (scale_high - scale_low);
    auto bucket = [&](double scale) {
        const double b = (scale - scale_low) * buckets_per_unit;
        return b <= 0 ? size_t(0) : std::min(size_t(b), buckets - 1);
    };
    count.assign(buckets + 1, 0);
    for (const auto& e : events)
        ++count[bucket(e.first) + 1];
    for (size_t b = 0; b < buckets; ++b)
        count[b + 1] += count[b];
    sorted.resize(num_events);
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

// The best crossing after scale_low, visiting the heap sweep's events: each dimension's next level
// after scale_low, then its further levels up to 2^B - 1 below scale_high. `events` is scratch holding
// (t, dimension << 9 | level). Returns 0 if there is no crossing.
inline double sorted_sweep(const float* unit_magnitudes,
                           size_t dim,
                           size_t bits,
                           double scale_low,
                           double scale_high,
                           std::vector<std::pair<double, uint32_t>>& events) {
    const int top = (1 << bits) - 1;
    // Accumulated in the heap sweep's order so the scores match bit for bit.
    double dot = 0, norm_squared = double(dim) * 0.25;
    events.clear();
    for (size_t d = 0; d < dim; ++d) {
        const int level = int(scale_low * unit_magnitudes[d] + kEps);
        dot += (level + 0.5) * unit_magnitudes[d];
        norm_squared += level * level + level;
        events.push_back(
            {double(level + 1) / unit_magnitudes[d], uint32_t(d) << 9 | uint32_t(level + 1)});
        for (int k = level + 2; k <= top; ++k) {
            const double scale = double(k) / unit_magnitudes[d];
            if (scale >= scale_high)
                break;
            events.push_back({scale, uint32_t(d) << 9 | uint32_t(k)});
        }
    }
    sort_events(events, scale_low, scale_high);
    double best = 0, best_scale = 0, best_squared = 0;
    for (const auto& [scale, packed] : events) {
        dot += unit_magnitudes[packed >> 9];
        norm_squared += 2.0 * double(packed & 511);  // (k+0.5)^2 - (k-0.5)^2
        // dot >= 0, so dot / sqrt(norm_squared) > best needs dot^2 > best^2 norm_squared. Skip the exact score
        // only when it falls short by far more than rounding error, so the winner and every
        // code are unchanged.
        if (dot * dot < best_squared * norm_squared * (1 - 1e-9))
            continue;
        const double score = dot / std::sqrt(norm_squared);
        if (score > best) {
            best = score;
            best_scale = scale;
            best_squared = best * best;
        }
    }
    return best_scale;
}

// The "sorted" setting: the exact sweep over the whole range.
inline double sorted(const float* unit_magnitudes,
                     size_t dim,
                     size_t bits,
                     std::vector<std::pair<double, uint32_t>>& events) {
    double scale_low, scale_high;
    range(unit_magnitudes, dim, bits, scale_low, scale_high);
    return sorted_sweep(unit_magnitudes, dim, bits, scale_low, scale_high, events);
}

// out[g] = score_at(a, dim, bits, scale_low + step * g) for g in [0, count), eight scales at a time.
// Each lane accumulates over the dimensions in score_at's order with the fused multiply-adds
// the compiler builds score_at from (-march=native contracts them), so every score equals
// score_at's bit for bit. tests/rescale_test.cpp checks the scores and the codes.
inline void grid_scores(const float* unit_magnitudes,
                        size_t dim,
                        size_t bits,
                        double scale_low,
                        double step,
                        size_t count,
                        double* out) {
    constexpr size_t lanes = 8;
    const __m256i top = _mm256_set1_epi32((1 << bits) - 1);
    const __m512d eps = _mm512_set1_pd(kEps), half = _mm512_set1_pd(0.5);
    for (size_t g0 = 0; g0 < count; g0 += lanes) {
        alignas(64) double scale[lanes], dot[lanes], norm_squared[lanes];
        for (size_t l = 0; l < lanes; ++l)
            scale[l] = scale_low + step * double(g0 + l);
        const __m512d tv = _mm512_load_pd(scale);
        __m512d nv = _mm512_setzero_pd(), dv = _mm512_setzero_pd();
        for (size_t d = 0; d < dim; ++d) {
            const __m512d ad = _mm512_set1_pd(double(unit_magnitudes[d]));
            const __m256i level =
                _mm256_min_epi32(_mm512_cvttpd_epi32(_mm512_fmadd_pd(tv, ad, eps)), top);
            const __m512d h = _mm512_add_pd(_mm512_cvtepi32_pd(level), half);
            nv = _mm512_fmadd_pd(h, ad, nv);
            dv = _mm512_fmadd_pd(h, h, dv);
        }
        _mm512_store_pd(dot, nv);
        _mm512_store_pd(norm_squared, dv);
        for (size_t l = 0; l < lanes && g0 + l < count; ++l)
            out[g0 + l] = dot[l] / std::sqrt(norm_squared[l]);
    }
}

// A grid of `cells` cells over the heap sweep's range, then the exact sweep over `window` cells
// on either side of the best grid point (none if window is 0).
inline double grid(const float* unit_magnitudes,
                   size_t dim,
                   size_t bits,
                   size_t cells,
                   size_t window,
                   std::vector<std::pair<double, uint32_t>>& events) {
    double scale_low, scale_high;
    range(unit_magnitudes, dim, bits, scale_low, scale_high);
    const double step = (scale_high - scale_low) / double(cells);
    double best = -1, best_scale = scale_low;
    size_t best_cell = 0;
    thread_local std::vector<double> scores;
    scores.resize(cells + 1);
    grid_scores(unit_magnitudes, dim, bits, scale_low, step, cells + 1, scores.data());
    for (size_t g = 0; g <= cells; ++g) {
        const double scale = scale_low + step * double(g);
        const double score = scores[g];
        if (score > best) {
            best = score;
            best_scale = scale;
            best_cell = g;
        }
    }
    if (!window)
        return best_scale;
    const double lo = scale_low + step * (double(best_cell) - double(window));
    const double hi = scale_low + step * (double(best_cell) + double(window));
    const double scale = sorted_sweep(
        unit_magnitudes, dim, bits, std::max(lo, scale_low), std::min(hi, scale_high), events);
    return scale > 0 ? scale : best_scale;
}

// The "grid" setting: 16 cells up to 4 bits, 64 above. Below 3 bits the exact sweep is cheap
// and a coarse grid often misses the optimum (the score is multimodal), so the exact sweep runs
// instead. The grid assumes near-Gaussian coordinates, as the index's random rotation produces;
// on heavy-tailed or sparse inputs it loses some cosine.
inline double grid_default(const float* unit_magnitudes,
                           size_t dim,
                           size_t bits,
                           std::vector<std::pair<double, uint32_t>>& events) {
    if (bits < 3)
        return sorted(unit_magnitudes, dim, bits, events);
    return grid(unit_magnitudes, dim, bits, bits <= 4 ? 16 : 64, 2, events);
}

// Magnitude codes for a chosen scale (before quantize_ex's negative-dimension flip).
inline void codes_at(
    const float* unit_magnitudes, size_t dim, size_t bits, double scale, uint8_t* out) {
    const int top = (1 << bits) - 1;
    for (size_t d = 0; d < dim; ++d)
        out[d] = uint8_t(std::min(int(scale * unit_magnitudes[d] + kEps), top));
}
}  // namespace mars::rescale
