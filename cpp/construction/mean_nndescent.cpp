#include "construction/mean_nndescent.hpp"
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>

namespace mars::construction {
namespace {
inline float dot(const float* a, const float* b, size_t dim) {
    float s = 0;
    for (size_t j = 0; j < dim; ++j)
        s += a[j] * b[j];
    return s;
}

struct spin {
    std::atomic<uint8_t> f{0};

    void lock() {
        while (f.exchange(1, std::memory_order_acquire))
            while (f.load(std::memory_order_relaxed))
                __builtin_ia32_pause();
    }

    void unlock() { f.store(0, std::memory_order_release); }
};
}  // namespace

mean_nndescent_stats mean_nndescent(const float* x,
                                    size_t n,
                                    size_t dim,
                                    size_t width,
                                    uint32_t* out,
                                    const mean_nndescent_options& options) {
    const size_t k = options.k, S = options.sample;
    if (n < 2 || k == 0 || width == 0 || width > k || S == 0)
        throw std::invalid_argument("mean_nndescent: bad sizes");
    const uint32_t none = std::numeric_limits<uint32_t>::max();
    std::vector<float> sim(n * k, -std::numeric_limits<float>::infinity());
    std::vector<uint32_t> id(n * k, none);
    std::vector<uint8_t> fresh(n * k, 0);  // 1: the entry is new (not sampled since it entered)
    // Each list's worst similarity, read without the lock to reject most offers early.
    std::vector<float> floor_(n, -std::numeric_limits<float>::infinity());
    std::unique_ptr<spin[]> locks(new spin[n]);
    // Pair similarity: fp32 dot products, or with options.int16 VNNI dot products of int16 copies.
    // One scale serves all vectors, so similarities order as those of the quantized vectors.
    const bool q16 = options.int16 && dim % 32 == 0 && mean_dot_vnni_available();
    std::vector<int16_t> xq(q16 ? n * dim : 0);
    if (q16) {
        float maxabs = 0, maxnorm = 0;
#pragma omp parallel for reduction(max : maxabs, maxnorm)
        for (size_t v = 0; v < n; ++v) {
            float n2 = 0;
            for (size_t j = 0; j < dim; ++j) {
                maxabs = std::max(maxabs, std::abs(x[v * dim + j]));
                n2 += x[v * dim + j] * x[v * dim + j];
            }
            maxnorm = std::max(maxnorm, std::sqrt(n2));
        }
        const float scale =
            maxabs > 0 ? 0.98f * std::min(32767.f / maxabs, 32768.f / maxnorm) : 1.f;
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n * dim; ++i)
            xq[i] = int16_t(std::lrint(x[i] * scale));
    }
    auto similarity = [&](size_t a, size_t b) {
        return q16 ? float(mean_dot_vnni(xq.data() + a * dim, xq.data() + b * dim, dim))
                   : dot(x + a * dim, x + b * dim, dim);
    };
    auto worst = [&](size_t v) {  // index of the worst entry of v's list
        const float* s = &sim[v * k];
        return size_t(std::min_element(s, s + k) - s);
    };
    // Offers y to xn's list under xn's lock: y replaces the worst entry if it scores higher and is
    // not in the list yet. Returns whether the list changed.
    auto offer = [&](size_t xn, uint32_t y, float s) {
        if (s <= std::atomic_ref<float>(floor_[xn]).load(std::memory_order_relaxed))
            return false;
        locks[xn].lock();
        bool changed = false;
        const size_t w = worst(xn);
        if (s > sim[xn * k + w] && std::find(&id[xn * k], &id[xn * k] + k, y) == &id[xn * k] + k) {
            sim[xn * k + w] = s;
            id[xn * k + w] = y;
            fresh[xn * k + w] = 1;
            std::atomic_ref<float>(floor_[xn])
                .store(sim[xn * k + worst(xn)], std::memory_order_relaxed);
            changed = true;
        }
        locks[xn].unlock();
        return changed;
    };
    // Random start: up to k distinct other nodes per list.
#pragma omp parallel
    {
        std::mt19937_64 rng(options.seed * 1000003 + uint64_t(omp_get_thread_num()));
#pragma omp for schedule(static)
        for (size_t v = 0; v < n; ++v) {
            size_t filled = 0;
            for (size_t tries = 0; filled < std::min(k, n - 1) && tries < 8 * k; ++tries) {
                const uint32_t y = uint32_t(rng() % n);
                if (y == v || std::find(&id[v * k], &id[v * k] + filled, y) != &id[v * k] + filled)
                    continue;
                id[v * k + filled] = y;
                sim[v * k + filled] = similarity(v, y);
                fresh[v * k + filled] = 1;
                ++filled;
            }
            floor_[v] = sim[v * k + worst(v)];
        }
    }
    mean_nndescent_stats stats;
    stats.int16 = q16;
    std::vector<uint32_t> new_neighbors(n * S), old_neighbors(n * S), reverse_new(n * S),
        reverse_old(n * S);
    std::vector<uint32_t> nn(n), no(n);
    std::unique_ptr<std::atomic<uint32_t>[]> rn(new std::atomic<uint32_t>[n]),
        ro(new std::atomic<uint32_t>[n]);
    for (size_t it = 0; it < options.iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        // 1. Sample up to S new entries (they turn old) and up to S old ones per list.
#pragma omp parallel
        {
            std::mt19937_64 rng(options.seed * 7919 + it * 104729 + uint64_t(omp_get_thread_num()));
            std::vector<size_t> fresh_at, old_at;
#pragma omp for schedule(static)
            for (size_t v = 0; v < n; ++v) {
                fresh_at.clear();
                old_at.clear();
                for (size_t j = 0; j < k; ++j)
                    if (id[v * k + j] != none)
                        (fresh[v * k + j] ? fresh_at : old_at).push_back(j);
                std::shuffle(fresh_at.begin(), fresh_at.end(), rng);
                std::shuffle(old_at.begin(), old_at.end(), rng);
                nn[v] = uint32_t(std::min(S, fresh_at.size()));
                no[v] = uint32_t(std::min(S, old_at.size()));
                for (size_t j = 0; j < nn[v]; ++j) {
                    new_neighbors[v * S + j] = id[v * k + fresh_at[j]];
                    fresh[v * k + fresh_at[j]] = 0;
                }
                for (size_t j = 0; j < no[v]; ++j)
                    old_neighbors[v * S + j] = id[v * k + old_at[j]];
                rn[v].store(0, std::memory_order_relaxed);
                ro[v].store(0, std::memory_order_relaxed);
            }
            // 2. Collect the reverses of the samples, up to S per node.
#pragma omp for schedule(static)
            for (size_t v = 0; v < n; ++v) {
                for (size_t j = 0; j < nn[v]; ++j) {
                    const uint32_t u = new_neighbors[v * S + j],
                                   at = rn[u].fetch_add(1, std::memory_order_relaxed);
                    if (at < S)
                        reverse_new[size_t(u) * S + at] = uint32_t(v);
                }
                for (size_t j = 0; j < no[v]; ++j) {
                    const uint32_t u = old_neighbors[v * S + j],
                                   at = ro[u].fetch_add(1, std::memory_order_relaxed);
                    if (at < S)
                        reverse_old[size_t(u) * S + at] = uint32_t(v);
                }
            }
        }
        // 3. Local joins: score each (new, new) and (new, old) pair once, offer it both ways.
        size_t pairs = 0, updates = 0;
#pragma omp parallel reduction(+ : pairs, updates)
        {
            std::vector<uint32_t> A, Bo;
#pragma omp for schedule(dynamic, 1024)
            for (size_t v = 0; v < n; ++v) {
                A.assign(new_neighbors.begin() + long(v * S),
                         new_neighbors.begin() + long(v * S + nn[v]));
                for (size_t j = 0; j < std::min<size_t>(S, rn[v].load(std::memory_order_relaxed));
                     ++j)
                    A.push_back(reverse_new[v * S + j]);
                Bo.assign(old_neighbors.begin() + long(v * S),
                          old_neighbors.begin() + long(v * S + no[v]));
                for (size_t j = 0; j < std::min<size_t>(S, ro[v].load(std::memory_order_relaxed));
                     ++j)
                    Bo.push_back(reverse_old[v * S + j]);
                std::sort(A.begin(), A.end());
                A.erase(std::unique(A.begin(), A.end()), A.end());
                std::sort(Bo.begin(), Bo.end());
                Bo.erase(std::unique(Bo.begin(), Bo.end()), Bo.end());
                for (size_t i = 0; i < A.size(); ++i) {
                    for (size_t j = i + 1; j < A.size(); ++j) {
                        const float s = similarity(A[i], A[j]);
                        ++pairs;
                        updates += offer(A[i], A[j], s) + offer(A[j], A[i], s);
                    }
                    for (uint32_t b : Bo) {
                        if (b == A[i])
                            continue;
                        const float s = similarity(A[i], b);
                        ++pairs;
                        updates += offer(A[i], b, s) + offer(b, A[i], s);
                    }
                }
            }
        }
        stats.seconds.push_back(
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        stats.changed.push_back(double(updates) / double(n * k));
        stats.pairs.push_back(pairs);
        stats.iterations = it + 1;
        if (stats.changed.back() < options.stop)
            break;
    }
    // Output rows best first, ties by lower id.
#pragma omp parallel for schedule(static)
    for (size_t v = 0; v < n; ++v) {
        std::vector<size_t> ord(k);
        std::iota(ord.begin(), ord.end(), size_t(0));
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
            const float sa = sim[v * k + a], sb = sim[v * k + b];
            return sa != sb ? sa > sb : id[v * k + a] < id[v * k + b];
        });
        uint32_t last = uint32_t(v == 0 ? 1 : 0);
        for (size_t j = 0; j < width; ++j) {
            const uint32_t y = id[v * k + ord[j]];
            if (y != none)
                last = y;
            out[v * width + j] = last;
        }
    }
    return stats;
}
}  // namespace mars::construction
