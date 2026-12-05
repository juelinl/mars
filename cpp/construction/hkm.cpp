#include "construction/hkm.hpp"
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace mars::construction {
namespace nearest = kernels::nearest;

namespace {
double seconds_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

double squared_norm(const float* values, size_t dim) {
    double s = 0;
    for (size_t k = 0; k < dim; ++k)
        s += double(values[k]) * values[k];
    return s;
}

// The fp32 best of a shortlist: the smallest exact_score, then the lowest id. Ids >= `count` mark
// missing entries.
void best_of(const float* values,
             const uint32_t* ids,
             size_t m,
             const float* centroids,
             const float* norms,
             size_t count,
             size_t dim,
             float& score,
             uint32_t& id) {
    score = std::numeric_limits<float>::infinity();
    id = UINT32_MAX;
    for (size_t j = 0; j < m; ++j) {
        const uint32_t c = ids[j];
        if (c >= count)
            continue;
        const float s = exact_score(values, centroids + size_t(c) * dim, norms[c], dim);
        if (s < score || (s == score && c < id))
            score = s, id = c;
    }
}

// The nearest centroid of rows [first, first + count): the back end's top m, then the fp32 best
// of those (coarse_rescore).
void nearest_rescored(const row_block& rows,
                      const nearest::packed_centroids& packed,
                      const float* centroids,
                      size_t first,
                      size_t count,
                      size_t m,
                      float* score,
                      uint32_t* label) {
    thread_local std::vector<float> s;
    thread_local std::vector<uint32_t> ids;
    s.resize(count * m);
    ids.resize(count * m);
    rows.top_m(packed, first, count, m, s.data(), ids.data());
    const size_t dim = packed.dim;
    for (size_t i = 0; i < count; ++i)
        best_of(rows.fp32() + (first + i) * dim,
                ids.data() + i * m,
                m,
                centroids,
                packed.norms.data(),
                packed.count,
                dim,
                score[i],
                label[i]);
}

size_t shortlist(size_t rescore, size_t centroids) {
    return std::min({rescore, centroids, size_t(32)});
}
}  // namespace

float exact_score(const float* values, const float* c, float c_norm, size_t dim) {
    // <x, c> in 16 lanes, lane l summing dimensions l, l + 16, ..., then summed across lanes.
    __m512 acc = _mm512_setzero_ps();
    for (size_t k = 0; k < dim; k += 16)
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(values + k), _mm512_loadu_ps(c + k), acc);
    return c_norm - 2.0f * _mm512_reduce_add_ps(acc);
}

row_block::row_block(
    const float* rows, size_t n, size_t dim, nearest_backend kind, uint16_t* bf16_storage)
    : rows_(rows), n_(n), dim_(dim), kind_(kind) {
    if (!nearest::uses_bf16(kind))
        return;
    if (!bf16_storage)
        owned_.reset(new uint16_t[n * dim]);
    bf16_ = bf16_storage ? bf16_storage : owned_.get();
    const size_t block = 4096;
#pragma omp parallel for schedule(static) if (n > 65536)
    for (size_t first = 0; first < n; first += block) {
        const size_t count = std::min(block, n - first);
        nearest::to_bf16(rows + first * dim, bf16_ + first * dim, count * dim);
    }
}

void row_block::top_m(const nearest::packed_centroids& c,
                      size_t first,
                      size_t count,
                      size_t m,
                      float* scores,
                      uint32_t* ids) const {
    if (c.kind != kind_)
        throw std::invalid_argument("row_block: centroid back end differs");
    const void* q = nearest::uses_bf16(kind_) ? static_cast<const void*>(bf16_ + first * dim_)
                                              : static_cast<const void*>(rows_ + first * dim_);
    nearest::top_m(c, q, count, m, scores, ids);
}

void row_block::top_m_rows(const nearest::packed_centroids& c,
                           const uint32_t* rows,
                           size_t count,
                           size_t m,
                           float* scores,
                           uint32_t* ids) const {
    if (c.kind != kind_)
        throw std::invalid_argument("row_block: centroid back end differs");
    if (nearest::uses_bf16(kind_)) {
        thread_local std::vector<uint16_t> scratch;
        scratch.resize(count * dim_);
        for (size_t i = 0; i < count; ++i)
            std::memcpy(scratch.data() + i * dim_, bf16_ + size_t(rows[i]) * dim_, dim_ * 2);
        nearest::top_m(c, scratch.data(), count, m, scores, ids);
    } else {
        thread_local std::vector<float> scratch;
        scratch.resize(count * dim_);
        for (size_t i = 0; i < count; ++i)
            std::memcpy(scratch.data() + i * dim_, rows_ + size_t(rows[i]) * dim_, dim_ * 4);
        nearest::top_m(c, scratch.data(), count, m, scores, ids);
    }
}

kmeans_result kmeans(const float* values,
                     size_t n,
                     size_t dim,
                     size_t k,
                     size_t iters,
                     nearest_backend kind,
                     uint64_t seed,
                     bool parallel,
                     size_t rescore) {
    kmeans_result result;
    result.centroids.assign(k * dim, 0.0f);
    result.labels.assign(n, 0);
    std::mt19937_64 rng(seed);
    if (n == 0)
        return result;
    if (n <= k) {  // each row its own centroid; the other centroids copy rows and stay empty
        for (size_t j = 0; j < k; ++j) {
            const size_t src = j < n ? j : rng() % n;
            std::memcpy(result.centroids.data() + j * dim, values + src * dim, dim * 4);
        }
        std::iota(result.labels.begin(), result.labels.end(), 0u);
        return result;
    }
    {  // k distinct rows, by a partial Fisher-Yates shuffle
        std::vector<uint32_t> order(n);
        std::iota(order.begin(), order.end(), 0u);
        for (size_t j = 0; j < k; ++j) {
            std::swap(order[j], order[j + rng() % (n - j)]);
            std::memcpy(
                result.centroids.data() + j * dim, values + size_t(order[j]) * dim, dim * 4);
        }
    }
    const row_block rows(values, n, dim, kind);
    std::vector<float> scores(n);
    const int threads = parallel ? omp_get_max_threads() : 1;
    std::vector<double> sums(size_t(threads) * k * dim);
    std::vector<size_t> counts(size_t(threads) * k);
    nearest::packed_centroids packed;
    constexpr size_t block = 256;
    for (size_t it = 0;; ++it) {
        nearest::pack(result.centroids.data(), k, dim, kind, packed);
        const size_t m = rescore ? shortlist(rescore, k) : 0;
#pragma omp parallel for schedule(dynamic, 4) if (parallel)
        for (size_t first = 0; first < n; first += block) {
            const size_t count = std::min(block, n - first);
            if (m)
                nearest_rescored(rows,
                                 packed,
                                 result.centroids.data(),
                                 first,
                                 count,
                                 m,
                                 scores.data() + first,
                                 result.labels.data() + first);
            else
                rows.top_m(
                    packed, first, count, 1, scores.data() + first, result.labels.data() + first);
        }
        if (it == iters)
            break;
        std::fill(sums.begin(), sums.end(), 0.0);
        std::fill(counts.begin(), counts.end(), 0);
#pragma omp parallel num_threads(threads) if (parallel)
        {
            const int t = parallel ? omp_get_thread_num() : 0;
            double* s = sums.data() + size_t(t) * k * dim;
            size_t* c = counts.data() + size_t(t) * k;
#pragma omp for schedule(static)
            for (size_t i = 0; i < n; ++i) {
                const uint32_t l = result.labels[i];
                ++c[l];
                for (size_t d = 0; d < dim; ++d)
                    s[l * dim + d] += values[i * dim + d];
            }
        }
        for (int t = 1; t < threads; ++t) {
            for (size_t i = 0; i < k * dim; ++i)
                sums[i] += sums[size_t(t) * k * dim + i];
            for (size_t j = 0; j < k; ++j)
                counts[j] += counts[size_t(t) * k + j];
        }
        for (size_t j = 0; j < k; ++j)
            if (counts[j])
                for (size_t d = 0; d < dim; ++d)
                    result.centroids[j * dim + d] = float(sums[j * dim + d] / double(counts[j]));
        // An empty cluster splits the largest one: both get its centroid, perturbed by a small
        // relative step in opposite directions, and half of its count.
        for (size_t j = 0; j < k; ++j) {
            if (counts[j])
                continue;
            const size_t big =
                size_t(std::max_element(counts.begin(), counts.begin() + k) - counts.begin());
            if (counts[big] < 2)
                break;
            for (size_t d = 0; d < dim; ++d) {
                const float v = result.centroids[big * dim + d],
                            eps = (d % 2 ? 1 : -1) * 1.0f / 1024;
                result.centroids[j * dim + d] = v * (1 + eps);
                result.centroids[big * dim + d] = v * (1 - eps);
            }
            counts[j] = counts[big] / 2;
            counts[big] -= counts[j];
            ++result.empty_splits;
        }
    }
    double total = 0;
#pragma omp parallel for reduction(+ : total) if (parallel)
    for (size_t i = 0; i < n; ++i)
        total += scores[i] + squared_norm(values + i * dim, dim);
    result.objective = total / double(n);
    return result;
}

hkm_model train_hkm(
    const float* sample, size_t n, size_t dim, const hkm_options& options, hkm_timing* timing) {
    hkm_sample in_memory;
    in_memory.num_rows = n;
    in_memory.coarse_subset = [&](size_t sub, float* dst) {
        for (size_t i = 0; i < sub; ++i)
            std::memcpy(dst + i * dim, sample + (i * n / sub) * dim, dim * 4);
    };
    in_memory.scan = [&](const hkm_sample::block_fn& visit) {
        visit(0, n, sample);
    };
    in_memory.parent_rows = [&](size_t, const uint32_t* members, size_t count, float* dst) {
        for (size_t result = 0; result < count; ++result)
            std::memcpy(dst + result * dim, sample + size_t(members[result]) * dim, dim * 4);
    };
    return train_hkm(in_memory, dim, options, timing);
}

hkm_model train_hkm(const hkm_sample& sample,
                    size_t dim,
                    const hkm_options& options,
                    hkm_timing* timing) {
    if (options.parents == 0 || options.leaves < options.parents)
        throw std::invalid_argument("hkm: need leaves >= parents > 0");
    const size_t n = sample.num_rows;
    hkm_model m;
    m.dim = dim;
    auto t = std::chrono::steady_clock::now();
    // Coarse k-means on an evenly strided subset, then every sample row to its nearest parent.
    const size_t sub = std::min(n, options.parents * options.coarse_points);
    std::vector<float> subset(sub * dim);
    sample.coarse_subset(sub, subset.data());
    auto coarse = kmeans(subset.data(),
                         sub,
                         dim,
                         options.parents,
                         options.coarse_iters,
                         options.kind,
                         options.seed,
                         true,
                         options.coarse_rescore);
    std::vector<float>().swap(subset);
    m.rescore = options.coarse_rescore;
    m.coarse = std::move(coarse.centroids);
    nearest::pack(m.coarse.data(), options.parents, dim, options.kind, m.coarse_packed);
    coarse.labels.assign(n, 0);
    {
        std::vector<float> score;
        constexpr size_t block = 512;
        const size_t short_m =
            options.coarse_rescore ? shortlist(options.coarse_rescore, options.parents) : 0;
        double total = 0;
        sample.scan(
            [&](size_t base, size_t rows_in, const float* values) {  // rows [base, base + rows_in)
                const row_block rows(values, rows_in, dim, options.kind);
                score.resize(rows_in);
                uint32_t* labels = coarse.labels.data() + base;
#pragma omp parallel for schedule(dynamic, 4)
                for (size_t first = 0; first < rows_in; first += block) {
                    const size_t count = std::min(block, rows_in - first);
                    if (short_m)
                        nearest_rescored(rows,
                                         m.coarse_packed,
                                         m.coarse.data(),
                                         first,
                                         count,
                                         short_m,
                                         score.data() + first,
                                         labels + first);
                    else
                        rows.top_m(
                            m.coarse_packed, first, count, 1, score.data() + first, labels + first);
                }
                double part = 0;
#pragma omp parallel for reduction(+ : part)
                for (size_t i = 0; i < rows_in; ++i)
                    part += score[i] + squared_norm(values + i * dim, dim);
                total += part;
            });
        m.coarse_objective = total / double(n);
    }
    if (timing)
        timing->coarse_seconds = seconds_since(t);

    // Members of each parent, and leaf shares proportional to occupancy: the floor of each quota,
    // then one more leaf for the largest remainders until the shares sum to o.leaves.
    t = std::chrono::steady_clock::now();
    const size_t P = options.parents;
    std::vector<size_t> start(P + 1, 0);
    for (uint32_t l : coarse.labels)
        ++start[l + 1];
    for (size_t p = 0; p < P; ++p)
        start[p + 1] += start[p];
    std::vector<uint32_t> members(n);
    {
        std::vector<size_t> cursor(start.begin(), start.end() - 1);
        for (size_t i = 0; i < n; ++i)
            members[cursor[coarse.labels[i]]++] = uint32_t(i);
    }
    std::vector<size_t> share(P);
    {
        std::vector<std::pair<double, size_t>> fraction(P);
        size_t used = 0;
        for (size_t p = 0; p < P; ++p) {
            const double quota =
                double(options.leaves) * double(start[p + 1] - start[p]) / double(n);
            share[p] = size_t(quota);
            used += share[p];
            fraction[p] = {quota - double(share[p]), p};
        }
        std::sort(fraction.begin(), fraction.end(), std::greater<>());
        for (size_t i = 0; used < options.leaves; ++i, ++used)
            ++share[fraction[i].second];
        // Every parent keeps at least one leaf, taken from the largest shares.
        size_t deficit = 0;
        for (auto& s : share)
            if (!s)
                s = 1, ++deficit;
        while (deficit--)
            --*std::max_element(share.begin(), share.end());
    }
    m.first_leaf.assign(P + 1, 0);
    for (size_t p = 0; p < P; ++p)
        m.first_leaf[p + 1] = m.first_leaf[p] + share[p];
    m.leaves.assign(options.leaves * dim, 0.0f);
    m.leaf_parent.resize(options.leaves);
    for (size_t p = 0; p < P; ++p)
        std::fill(m.leaf_parent.begin() + m.first_leaf[p],
                  m.leaf_parent.begin() + m.first_leaf[p + 1],
                  uint32_t(p));
    if (sample.parents_known)
        sample.parents_known(coarse.labels, start);
    if (timing)
        timing->split_seconds = seconds_since(t);

    // Per-parent leaf k-means, largest parents first so that the longest jobs start early.
    t = std::chrono::steady_clock::now();
    std::vector<size_t> order(P);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return start[a + 1] - start[a] > start[b + 1] - start[b];
    });
    double leaf_total = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : leaf_total)
    for (size_t i = 0; i < P; ++i) {
        const size_t p = order[i], count = start[p + 1] - start[p];
        std::vector<float> rows(count * dim);
        sample.parent_rows(p, members.data() + start[p], count, rows.data());
        auto leaf = kmeans(rows.data(),
                           count,
                           dim,
                           share[p],
                           options.leaf_iters,
                           options.kind,
                           options.seed ^ (p + 1) * 0x9E3779B97F4A7C15ull,
                           false,
                           options.coarse_rescore);
        if (count == 0)  // no sample members: the parent's single leaf sits on the parent
            std::memcpy(leaf.centroids.data(), m.coarse.data() + p * dim, dim * 4);
        std::memcpy(
            m.leaves.data() + m.first_leaf[p] * dim, leaf.centroids.data(), share[p] * dim * 4);
        leaf_total += leaf.objective * double(count);
    }
    m.leaf_objective = leaf_total / double(n);
    m.leaf_packed.resize(P);
#pragma omp parallel for schedule(dynamic, 16)
    for (size_t p = 0; p < P; ++p)
        nearest::pack(
            m.leaves.data() + m.first_leaf[p] * dim, share[p], dim, options.kind, m.leaf_packed[p]);
    if (timing)
        timing->leaf_seconds = seconds_since(t);
    return m;
}

void assign(const hkm_model& m,
            const row_block& rows,
            size_t probes,
            uint32_t* leaf,
            float* score,
            assign_profile* profile) {
    auto t = std::chrono::steady_clock::now();
    auto lap = [&](double assign_profile::*field) {
        if (profile)
            profile->*field += seconds_since(t);
        t = std::chrono::steady_clock::now();
    };
    const size_t n = rows.size(), P = std::min(probes, m.parents()), parents = m.parents();
    if (P == 0 || P > 32)
        throw std::invalid_argument("hkm assign: probes must be in 1..32");
    if (n * P >= (size_t(1) << 32))
        throw std::invalid_argument("hkm assign: too many rows per call");
    std::vector<uint32_t> parent(n * P);
    std::vector<float> parent_score(n * P);
    constexpr size_t block = 512;
    // With rescoring, the back end's top max(P, rescore) parents (at most 32) are rescored in fp32,
    // and the best P by score, then id, are probed.
    const size_t coarse_m = m.rescore ? std::min({std::max(P, m.rescore), parents, size_t(32)}) : P;
#pragma omp parallel for schedule(dynamic, 4)
    for (size_t first = 0; first < n; first += block) {
        const size_t count = std::min(block, n - first);
        if (!m.rescore) {
            rows.top_m(m.coarse_packed,
                       first,
                       count,
                       P,
                       parent_score.data() + first * P,
                       parent.data() + first * P);
            continue;
        }
        thread_local std::vector<float> s;
        thread_local std::vector<uint32_t> ids;
        thread_local std::vector<std::pair<float, uint32_t>> exact;
        s.resize(count * coarse_m);
        ids.resize(count * coarse_m);
        rows.top_m(m.coarse_packed, first, count, coarse_m, s.data(), ids.data());
        for (size_t i = 0; i < count; ++i) {
            const float* values = rows.fp32() + (first + i) * m.dim;
            exact.clear();
            for (size_t j = 0; j < coarse_m; ++j) {
                const uint32_t c = ids[i * coarse_m + j];
                if (c < parents)
                    exact.push_back({exact_score(values,
                                                 m.coarse.data() + size_t(c) * m.dim,
                                                 m.coarse_packed.norms[c],
                                                 m.dim),
                                     c});
            }
            std::sort(exact.begin(), exact.end());
            for (size_t result = 0; result < P; ++result) {
                parent[(first + i) * P + result] =
                    result < exact.size() ? exact[result].second : exact.back().second;
                parent_score[(first + i) * P + result] =
                    result < exact.size() ? exact[result].first : exact.back().first;
            }
        }
    }
    lap(&assign_profile::coarse_seconds);
    // Group the (row, rank) entries by parent, so each parent's leaves are scanned once for all
    // rows that probe it.
    const int threads = omp_get_max_threads();
    std::vector<size_t> hist(size_t(threads) * parents, 0), start(parents + 1, 0);
    std::vector<uint32_t> entries(n * P);
#pragma omp parallel num_threads(threads)
    {
        const int t = omp_get_thread_num();
        size_t* h = hist.data() + size_t(t) * parents;
#pragma omp for schedule(static)
        for (size_t e = 0; e < n * P; ++e)
            ++h[parent[e]];
#pragma omp single
        {
            for (size_t p = 0; p < parents; ++p) {
                size_t base = start[p];
                for (int u = 0; u < threads; ++u) {
                    const size_t c = hist[size_t(u) * parents + p];
                    hist[size_t(u) * parents + p] = base;
                    base += c;
                }
                start[p + 1] = base;
            }
        }
#pragma omp for schedule(static)
        for (size_t e = 0; e < n * P; ++e)
            entries[h[parent[e]]++] = uint32_t(e);
    }
    lap(&assign_profile::group_seconds);
    std::vector<float> cand_score(n * P);
    std::vector<uint32_t> cand_leaf(n * P);
#pragma omp parallel
    {
        std::vector<uint32_t> ids;
        std::vector<float> s;
        std::vector<uint32_t> local;
#pragma omp for schedule(dynamic, 1)
        for (size_t p = 0; p < parents; ++p) {
            for (size_t first = start[p]; first < start[p + 1]; first += 1024) {
                const size_t count = std::min<size_t>(1024, start[p + 1] - first);
                ids.resize(count);
                s.resize(count);
                local.resize(count);
                for (size_t i = 0; i < count; ++i)
                    ids[i] = uint32_t(entries[first + i] / P);
                const size_t share = m.first_leaf[p + 1] - m.first_leaf[p];
                const size_t leaf_m = m.rescore ? shortlist(m.rescore, share) : 0;
                if (leaf_m) {  // the top leaf_m leaves, then the fp32 best of those
                    thread_local std::vector<float> ls;
                    thread_local std::vector<uint32_t> lids;
                    ls.resize(count * leaf_m);
                    lids.resize(count * leaf_m);
                    rows.top_m_rows(
                        m.leaf_packed[p], ids.data(), count, leaf_m, ls.data(), lids.data());
                    const float* centroids = m.leaves.data() + m.first_leaf[p] * m.dim;
                    for (size_t i = 0; i < count; ++i)
                        best_of(rows.fp32() + size_t(ids[i]) * m.dim,
                                lids.data() + i * leaf_m,
                                leaf_m,
                                centroids,
                                m.leaf_packed[p].norms.data(),
                                share,
                                m.dim,
                                s[i],
                                local[i]);
                } else
                    rows.top_m_rows(m.leaf_packed[p], ids.data(), count, 1, s.data(), local.data());
                for (size_t i = 0; i < count; ++i) {
                    cand_score[entries[first + i]] = s[i];
                    cand_leaf[entries[first + i]] = uint32_t(m.first_leaf[p] + local[i]);
                }
            }
        }
    }
    lap(&assign_profile::leaf_seconds);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; ++i) {
        size_t best = i * P;
        for (size_t result = i * P + 1; result < (i + 1) * P; ++result)
            if (cand_score[result] < cand_score[best])
                best = result;
        leaf[i] = cand_leaf[best];
        score[i] = cand_score[best];
    }
    lap(&assign_profile::select_seconds);
}

void assign_exact(const hkm_model& m, const row_block& rows, uint32_t* leaf, float* score) {
    assign_exact(m, rows, m.coarse_packed.kind, leaf, score);
}

void assign_exact(
    const hkm_model& m, const row_block& rows, nearest_backend kind, uint32_t* leaf, float* score) {
    nearest::packed_centroids all;
    nearest::pack(m.leaves.data(), m.leaf_count(), m.dim, kind, all);
    constexpr size_t block = 256;
#pragma omp parallel for schedule(dynamic, 1)
    for (size_t first = 0; first < rows.size(); first += block)
        rows.top_m(
            all, first, std::min(block, rows.size() - first), 1, score + first, leaf + first);
}
}  // namespace mars::construction
