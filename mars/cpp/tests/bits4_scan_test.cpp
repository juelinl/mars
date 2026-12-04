// kernels/fastscan/fastscan_bits4_avx512.hpp and kernels/scan/bucket_tile_bits4_avx512.hpp: the
// 4-bit query (levels -7..7 in steps of delta = max |q| / 7) against scalar sums recomputed here
// from random 1-bit codes. The tables, accumulate_bits4 at 1, 2 and 4 query tokens per load, and
// the bucket tiles (float bins, 16-bit bins, unscaled, partitioned) must match exactly. Token
// counts that are not a multiple of 32 leave partial code blocks.
#include <fmt/format.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>
#include "core/print.hpp"
#include "core/rabitq/fastscan.hpp"
#include "kernels/scan/bucket_tile_bits4_avx512.hpp"
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

static void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

namespace {
struct test_cache {
    std::vector<int> docs;
    std::vector<float> factors;
    std::vector<uint8_t> codes;
    size_t code_bytes = 0;

    const int* packed_cluster_doc_ids(size_t) const { return docs.data(); }

    const float* packed_cluster_factors(size_t) const { return factors.data(); }

    const uint8_t* packed_cluster_codes(size_t) const { return codes.data(); }

    size_t code_bytes_per_vector() const { return code_bytes; }
};

using entry = std::tuple<size_t, int, float>;

struct float_bins {
    using score_type = float;
    std::vector<entry> entries;

    void add(size_t token, int doc, float score) { entries.emplace_back(token, doc, score); }
};

struct test_arena {  // the arena interface scan_bucket_tile_partitioned_bits4 writes
    std::vector<int> ids;
    std::vector<float> scores;
    std::vector<std::tuple<size_t, size_t, size_t>> runs;  // token, begin, end
    size_t used = 0;

    size_t reserve(size_t n) {
        ids.resize(used + n);
        scores.resize(used + n);
        return used;
    }

    void close_run(size_t token, size_t begin, size_t end) { runs.emplace_back(token, begin, end); }

    void trim(size_t next) { used = next; }
};

struct packed_bins {
    using score_type = uint16_t;
    float scale = 1;
    std::vector<std::tuple<size_t, int, uint16_t>> entries;

    void add(size_t token, int doc, uint16_t score) { entries.emplace_back(token, doc, score); }
};
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    std::mt19937 random(10092026);
    std::normal_distribution<float> normal;
    size_t tile_checks = 0;
    for (size_t dim : {64, 128, 192})
        for (int trial = 0; trial < 30; ++trial) {
            constexpr size_t kTokens = 6;
            std::vector<float> queries[kTokens];
            std::vector<int> levels[kTokens];
            std::vector<kernels::bits4_tables> tables;
            for (size_t q = 0; q < kTokens; ++q) {
                queries[q].resize(dim);
                levels[q].resize(dim);
                // Token 5 is a zero row (a padded query token); token 4 has one large outlier, so
                // most of its levels round to 0.
                for (size_t d = 0; d < dim; ++d)
                    queries[q][d] = q == 5 ? 0.0f : normal(random);
                if (q == 4)
                    queries[q][random() % dim] = 40.0f;
                float top = 0;
                for (float v : queries[q])
                    top = std::max(top, std::fabs(v));
                const float delta = top > 0 ? top / 7.0f : 0.0f;
                int magnitude = 0;
                for (size_t d = 0; d < dim; ++d) {
                    levels[q][d] =
                        top > 0
                            ? int(std::clamp(std::nearbyint(queries[q][d] / delta), -7.0f, 7.0f))
                            : 0;
                    magnitude += std::abs(levels[q][d]);
                }
                tables.push_back(kernels::make_bits4_tables(queries[q].data(), dim));
                const auto& t = tables.back();
                check(t.table.size() == dim * 4, "table size");
                check(t.score_scale == delta / 2, "score scale = delta / 2");
                check(t.bound == t.score_scale * float(magnitude), "bound = delta / 2 * sum |q_s|");
                // Entry e of codebook c is 28 + sum_k s_k level[4c + k], where s_k is +1 if bit k
                // of e is set and -1 otherwise.
                for (size_t c = 0; c < dim / 4; ++c)
                    for (size_t e = 0; e < 16; ++e) {
                        int expected = 28;
                        for (size_t k = 0; k < 4; ++k)
                            expected += ((e >> k) & 1 ? 1 : -1) * levels[q][c * 4 + k];
                        check(t.table[c * 16 + e] == expected,
                              "entry = 28 + sum_k s_k q_s[4c + k]");
                    }
            }
            // Random codes for n tokens, the last block partial; document IDs ascend, with runs of
            // repeated IDs.
            const size_t n = 32 * (random() % 3) + 1 + random() % 32, blocks = (n + 31) / 32;
            const size_t bytes = dim / 8;
            std::vector<uint8_t> raw(n * bytes);
            for (auto& b : raw)
                b = uint8_t(random());
            test_cache cache;
            cache.code_bytes = bytes;
            cache.codes.resize(blocks * 32 * bytes);
            rabitq::fastscan::pack_codes(dim, raw.data(), n, cache.codes.data());
            int doc = 0;
            for (size_t i = 0; i < n; ++i) {
                if (random() % 3 == 0)
                    doc += 1 + int(random() % 2);
                cache.docs.push_back(doc);
                cache.factors.push_back(
                    trial % 2 ? 1.0f : 0.25f + 0.75f * float(random() % 1000) / 1000.0f);
            }
            // Reference sums: 7 * dim + sum_i s_i level[i], s_i = +1 where bit i is set. Padding
            // lanes past n have all bits clear.
            auto reference = [&](size_t q, size_t i) {
                int sum = int(7 * dim);
                for (size_t d = 0; d < dim; ++d) {
                    const bool set = i < n && (raw[i * bytes + d / 8] >> (d % 8)) & 1;
                    sum += (set ? 1 : -1) * levels[q][d];
                }
                return sum;
            };
            const uint8_t* t[kTokens];
            for (size_t q = 0; q < kTokens; ++q)
                t[q] = tables[q].table.data();
            for (size_t b = 0; b < blocks; ++b) {
                const uint8_t* block = cache.codes.data() + b * 32 * bytes;
                alignas(64) int32_t one[32], two[64], four[128];
                for (size_t q = 0; q < kTokens; ++q) {
                    kernels::accumulate_bits4<1>(block, t + q, one, dim);
                    for (size_t i = 0; i < 32; ++i)
                        check(one[i] == reference(q, b * 32 + i), "1-token sums");
                }
                kernels::accumulate_bits4<2>(block, t + 3, two, dim);
                kernels::accumulate_bits4<4>(block, t + 2, four, dim);
                for (size_t i = 0; i < 32; ++i) {
                    for (size_t q = 0; q < 2; ++q)
                        check(two[q * 32 + i] == reference(3 + q, b * 32 + i), "2-token sums");
                    for (size_t q = 0; q < 4; ++q)
                        check(four[q * 32 + i] == reference(2 + q, b * 32 + i), "4-token sums");
                }
            }
            // The tile visits tokens 0..5 in batches of 4 + 2, 2 + 2 + 2 and 1 x 6. It keeps, per
            // token, 16-lane group and run of one document, the maximum of (sum - 7 * dim) *
            // score_scale * factor when positive.
            std::vector<std::pair<size_t, size_t>> visits;
            for (size_t q = 0; q < kTokens; ++q)
                visits.emplace_back(0, q);
            std::vector<entry> expected;
            for (size_t q = 0; q < kTokens; ++q)
                for (size_t g = 0; g * 16 < n; ++g) {
                    const size_t end = std::min(n, g * 16 + 16);
                    for (size_t i = g * 16; i < end;) {
                        size_t j = i;
                        float best = -INFINITY;
                        for (; j < end && cache.docs[j] == cache.docs[i]; ++j)
                            best = std::max(best,
                                            float(float(reference(q, j) - int(7 * dim)) *
                                                  tables[q].score_scale) *
                                                cache.factors[j]);
                        if (best > 0)
                            expected.emplace_back(q, cache.docs[i], best);
                        i = j;
                    }
                }
            auto sorted = [](auto v) {
                std::sort(v.begin(), v.end());
                return v;
            };
            float bound = 0;
            for (const auto& x : tables)
                bound = std::max(bound, x.bound);
            // The partitioned tile (csr regroup) writes one run per token, holding each document
            // once with its maximum over the bucket.
            std::vector<entry> expected_partitioned;
            for (const auto& [q, d, v] : expected) {
                bool merged = false;
                for (auto& [q2, d2, v2] : expected_partitioned)
                    if (q2 == q && d2 == d)
                        v2 = std::max(v2, v), merged = true;
                if (!merged)
                    expected_partitioned.emplace_back(q, d, v);
            }
            const bool unit = trial % 2 == 1;  // factors all 1, as in sign-only records
            for (int split = 0; split < 3; ++split) {
                float_bins bins, unscaled;
                test_arena arena;
                packed_bins packed;
                packed.scale = 65535.0f / bound;
                auto run = [&](auto batch, size_t q) {
                    constexpr size_t B = decltype(batch)::value;
                    kernels::scan_bucket_tile_bits4<B>(
                        cache, 0, visits.data() + q, tables, dim, n, bins);
                    kernels::scan_bucket_tile_bits4<B>(
                        cache, 0, visits.data() + q, tables, dim, n, packed);
                    kernels::scan_bucket_tile_partitioned_bits4<B>(
                        cache, 0, visits.data() + q, tables, dim, n, arena);
                    if (unit)
                        kernels::scan_bucket_tile_bits4<B, test_cache, float_bins, false>(
                            cache, 0, visits.data() + q, tables, dim, n, unscaled);
                };
                if (split == 0) {
                    run(std::integral_constant<size_t, 4>{}, 0);
                    run(std::integral_constant<size_t, 2>{}, 4);
                } else if (split == 1)
                    for (size_t q = 0; q < kTokens; q += 2)
                        run(std::integral_constant<size_t, 2>{}, q);
                else
                    for (size_t q = 0; q < kTokens; ++q)
                        run(std::integral_constant<size_t, 1>{}, q);
                check(sorted(bins.entries) == sorted(expected),
                      "tile: kept segment maxima, float bins");
                if (unit)
                    check(sorted(unscaled.entries) == sorted(expected),
                          "unscaled tile (factors 1): same entries");
                std::vector<entry> partitioned;
                for (const auto& [token, b, e] : arena.runs) {
                    for (size_t i = b; i < e; ++i) {
                        check(i == b || arena.ids[i] > arena.ids[i - 1],
                              "partitioned run: document IDs ascending");
                        partitioned.emplace_back(token, arena.ids[i], arena.scores[i]);
                    }
                }
                check(sorted(partitioned) == sorted(expected_partitioned),
                      "partitioned tile: each document's bucket maximum");
                // 16-bit bins hold ceil(score * scale), scale = 65535 / the largest bound, so no
                // kept score saturates.
                std::vector<std::tuple<size_t, int, uint16_t>> expected16;
                for (const auto& [q, d, s] : expected) {
                    const float units = std::ceil(s * packed.scale);
                    check(units <= 65535.0f * (1 + 1e-6f), "bins16 bound: no kept score saturates");
                    expected16.emplace_back(q, d, uint16_t(std::min(units, 65535.0f)));
                }
                check(sorted(packed.entries) == sorted(expected16),
                      "tile: kept segment maxima, 16-bit bins");
                tile_checks += expected.size();
            }
        }
    // make_bits4_query_tables: one step for the whole query (the largest |q| over all tokens / 7)
    // and score_scale 1, so the unscaled tile keeps the exact integer sums sum_i s_i level[i].
    size_t integer_checks = 0;
    for (size_t dim : {64, 128}) {
        constexpr size_t kTokens = 5;
        std::vector<std::vector<float>> rows(kTokens, std::vector<float>(dim));
        for (auto& r : rows)
            for (auto& v : r)
                v = normal(random);
        rows[2].assign(dim, 0.0f);  // a zero row (a padded query token)
        float top = 0;
        for (const auto& r : rows)
            for (float v : r)
                top = std::max(top, std::fabs(v));
        const float* ptr[kTokens];
        for (size_t t = 0; t < kTokens; ++t)
            ptr[t] = rows[t].data();
        float unit = 0;
        const auto tables = kernels::make_bits4_query_tables(ptr, kTokens, dim, &unit);
        check(unit == top / 14.0f, "query tables: unit = delta / 2");
        const size_t n = 45, bytes = dim / 8;
        std::vector<uint8_t> raw(n * bytes);
        for (auto& b : raw)
            b = uint8_t(random());
        test_cache cache;
        cache.code_bytes = bytes;
        cache.codes.resize(64 * bytes);
        rabitq::fastscan::pack_codes(dim, raw.data(), n, cache.codes.data());
        for (size_t i = 0; i < n; ++i)
            cache.docs.push_back(int(i)), cache.factors.push_back(1.0f);
        std::vector<std::pair<size_t, size_t>> visits;
        for (size_t t = 0; t < kTokens; ++t)
            visits.emplace_back(0, t);
        float_bins bins;
        for (size_t t = 0; t < kTokens; ++t)
            kernels::scan_bucket_tile_bits4<1, test_cache, float_bins, false>(
                cache, 0, visits.data() + t, tables, dim, n, bins);
        std::vector<entry> expected;
        for (size_t t = 0; t < kTokens; ++t) {
            check(tables[t].score_scale == 1.0f || t == 2, "query tables: score_scale 1");
            for (size_t i = 0; i < n; ++i) {
                int sum = 0;
                for (size_t d = 0; d < dim; ++d) {
                    const int level =
                        int(std::clamp(std::nearbyint(rows[t][d] / (top / 7.0f)), -7.0f, 7.0f));
                    sum += ((raw[i * bytes + d / 8] >> (d % 8)) & 1 ? 1 : -1) * level;
                }
                if (sum > 0)
                    expected.emplace_back(t, int(i), float(sum));
            }
        }
        auto sorted = [](auto v) {
            std::sort(v.begin(), v.end());
            return v;
        };
        check(sorted(bins.entries) == sorted(expected),
              "query tables: exact integer scores, one unit");
        integer_checks += expected.size();
    }
    mars::print_line(
        "bits4 FastScan matches the scalar 4-bit query sums ({tile_checks} kept tile entries checked; "
        "{integer_checks} integer)",
        "tile_checks"_a = tile_checks,
        "integer_checks"_a = integer_checks);
}
