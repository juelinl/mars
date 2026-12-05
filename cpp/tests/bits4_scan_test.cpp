// kernels/fastscan/fastscan_bits4_avx512.hpp and kernels/scan/leaf_tile_signs_avx512.hpp: the
// 4-bit query with one step for the whole query (levels -7..7 in steps of delta = max |q| / 7 over
// all its tokens) against scalar sums recomputed here from random 1-bit codes. The tables,
// accumulate_bits4 at 1, 2 and 4 query tokens per load, and the leaf tile (the kept segment
// maxima appended to the bins as packed 16-bit entries) must match exactly, for every batch split.
// Token counts that are not a multiple of 32 leave partial code blocks.
#include <fmt/format.h>
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>
#include "core/print.hpp"
#include "core/rabitq/fastscan.hpp"
#include "kernels/scan/leaf_tile_signs_avx512.hpp"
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
    std::vector<uint8_t> codes;
    size_t code_bytes = 0;

    const int* packed_leaf_doc_ids(size_t) const { return docs.data(); }

    const uint8_t* packed_leaf_codes(size_t) const { return codes.data(); }

    size_t code_bytes_per_vector() const { return code_bytes; }
};

using entry = std::tuple<size_t, int, uint16_t>;  // query token, document, score

// The bins' add_group interface (search/stages/reduce/bins.hpp): each kept lane's packed entry is
// offset | score << 16, offset the document's low `shift` bits.
struct test_bins {
    float scale = 1;
    unsigned shift = 16;
    std::vector<entry> entries;

    void add_group(size_t token, __mmask16 keep, __m512i id, __m512i packed) {
        alignas(64) int ids[16];
        alignas(64) uint32_t values[16];
        _mm512_store_si512(ids, id);
        _mm512_store_si512(values, packed);
        for (int lane = 0; lane < 16; ++lane)
            if (keep >> lane & 1) {
                check((values[lane] & 0xffff) == (uint32_t(ids[lane]) & ((1u << shift) - 1)),
                      "packed entry: the document's offset in its range");
                entries.emplace_back(token, ids[lane], uint16_t(values[lane] >> 16));
            }
    }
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
            std::vector<std::vector<float>> rows(kTokens, std::vector<float>(dim));
            // Token 5 is a zero row (a padded query token); token 4 has one large outlier, so most
            // levels of every token round to 0 in some trials.
            for (size_t q = 0; q < kTokens; ++q)
                for (size_t d = 0; d < dim; ++d)
                    rows[q][d] = q == 5 ? 0.0f : normal(random);
            if (trial % 3 == 0)
                rows[4][random() % dim] = 40.0f;
            float top = 0;
            for (const auto& r : rows)
                for (float v : r)
                    top = std::max(top, std::fabs(v));
            const float delta = top / 7.0f;
            std::vector<std::vector<int>> levels(kTokens, std::vector<int>(dim));
            for (size_t q = 0; q < kTokens; ++q)
                for (size_t d = 0; d < dim; ++d)
                    levels[q][d] = int(std::clamp(std::nearbyint(rows[q][d] / delta), -7.0f, 7.0f));
            const float* ptr[kTokens];
            for (size_t q = 0; q < kTokens; ++q)
                ptr[q] = rows[q].data();
            float unit = 0;
            const auto tables = kernels::make_bits4_query_tables(ptr, kTokens, dim, &unit);
            check(unit == top / 14.0f, "query tables: unit = delta / 2");
            for (size_t q = 0; q < kTokens; ++q) {
                const auto& t = tables[q];
                check(t.table.size() == dim * 4, "table size");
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
            // token, 16-lane group and run of one document, the maximum of sum - 7 * dim when
            // positive, as an exact integer.
            std::vector<std::pair<size_t, size_t>> visits;
            for (size_t q = 0; q < kTokens; ++q)
                visits.emplace_back(0, q);
            std::vector<entry> expected;
            for (size_t q = 0; q < kTokens; ++q)
                for (size_t g = 0; g * 16 < n; ++g) {
                    const size_t end = std::min(n, g * 16 + 16);
                    for (size_t i = g * 16; i < end;) {
                        size_t j = i;
                        int best = INT32_MIN;
                        for (; j < end && cache.docs[j] == cache.docs[i]; ++j)
                            best = std::max(best, reference(q, j) - int(7 * dim));
                        if (best > 0)
                            expected.emplace_back(q, cache.docs[i], uint16_t(best));
                        i = j;
                    }
                }
            std::sort(expected.begin(), expected.end());
            for (int split = 0; split < 3; ++split) {
                test_bins bins;
                auto run = [&](auto batch, size_t q) {
                    constexpr size_t B = decltype(batch)::value;
                    kernels::scan_leaf_tile_signs<B>(
                        cache, 0, visits.data() + q, tables, dim, n, bins);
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
                std::sort(bins.entries.begin(), bins.entries.end());
                check(bins.entries == expected, "tile: kept segment maxima, exact integers");
                tile_checks += expected.size();
            }
        }
    mars::print_line(
        "bits4 FastScan matches the scalar 4-bit query sums ({tile_checks} kept tile entries checked)",
        "tile_checks"_a = tile_checks);
}
