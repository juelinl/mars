// The placement orders (construction/placement_order.hpp) against a Python reference implementation
// of the same orders on synthetic inputs: every document chain variant at two seeds and the IVF
// leaf chain (one end and both ends). The expected values are FNV-1a hashes of the reference's
// uint32 order files. They match only if the ports reproduce numpy exactly, so numpy's PCG64
// doubles and pairwise float summation are checked first.
#include "construction/placement_order.hpp"
#include <fmt/format.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/print.hpp"
using namespace mars::construction;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}

uint64_t fnv(const std::vector<uint32_t>& v) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint32_t x : v)
        for (int b = 0; b < 4; ++b) {
            h ^= (x >> (8 * b)) & 0xff;
            h *= 0x100000001b3ull;
        }
    return h;
}

uint32_t mix(uint64_t i, uint64_t j, uint64_t s) {
    uint32_t x = uint32_t((i * 2654435761ull + j * 40503ull + s) & 0xffffffffull);
    x ^= x >> 13;
    x *= 0x5bd1e995u;
    x ^= x >> 15;
    return x;
}

bool permutation(const std::vector<uint32_t>& v) {
    std::vector<bool> seen(v.size(), false);
    for (uint32_t x : v) {
        if (x >= v.size() || seen[x])
            return false;
        seen[x] = true;
    }
    return true;
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        // numpy's default_rng(seed).random(k).
        const std::pair<uint64_t, std::vector<double>> rng_cases[] = {
            {1,
             {0.5118216247002567,
              0.9504636963259353,
              0.14415961271963373,
              0.9486494471372439,
              0.31183145201048545}},
            {12345678901ull, {0.8361377783790088, 0.3167040550006629, 0.06486628578971165}},
            {0, {0.6369616873214543, 0.2697867137638703}}};
        for (const auto& [seed, expected] : rng_cases) {
            numpy_compat::pcg64 g(seed);
            for (double e : expected)
                check(g.next_double() == e,
                      "pcg64 differs from numpy (seed " + std::to_string(seed) + ")");
        }
        // numpy's pairwise summation of 1e8 followed by 127 ones: the first of its eight
        // accumulators keeps 1e8 (its 15 ones round away) and the other seven reach 16 each,
        // whereas a sequential float sum would lose every one.
        {
            std::vector<float> a(128, 1.f);
            a[0] = 1e8f;
            check(numpy_compat::pairwise_sum(a.data(), a.size()) == 100000112.f, "pairwise sum");
        }

        // Document chains on a 400-document kNN graph of 5 components: 16 neighbours and 31
        // candidates per document, all near it within its component.
        const size_t n = 400, m = n / 5;
        std::vector<uint32_t> graph(n * 16), cand(n * 31);
        for (size_t i = 0; i < n; ++i) {
            const size_t g = i % 5;
            for (size_t j = 0; j < 16; ++j)
                graph[i * 16 + j] = uint32_t(g + 5 * ((i / 5 + mix(i, j, 7) % 17 + m - 8) % m));
            for (size_t j = 0; j < 31; ++j)
                cand[i * 31 + j] = uint32_t(g + 5 * ((i / 5 + mix(i, j, 11) % 41 + m - 20) % m));
        }

        struct chain_case {
            const char* variant;
            uint64_t seed, hash;
        };

        const chain_case chains[] = {{"base", 1, 0xc7504b7b05618a4dull},
                                     {"base", 3, 0x14c3648e41de0615ull},
                                     {"twohop", 1, 0x3302b2db16482b31ull},
                                     {"twohop", 3, 0x3bf6af011a2db6adull},
                                     {"mean", 1, 0x63e0052fea64ef55ull},
                                     {"mean", 3, 0xda3ff5a7d67cd445ull},
                                     {"twohop+mean", 1, 0xea134c9502acc4c5ull},
                                     {"twohop+mean", 3, 0x24d8923ab7238cc1ull},
                                     {"dfs", 1, 0x2feb860339f1e59dull},
                                     {"dfs", 3, 0x147b70697765f641ull},
                                     {"dfs+mean", 1, 0xda16525e3fcc3bb9ull},
                                     {"dfs+mean", 3, 0x12672e3c6ee20d59ull}};
        for (const auto& c : chains) {
            chain_stats st;
            const auto order =
                chain_order(graph.data(), n, 16, 16, cand.data(), 31, c.variant, c.seed, &st);
            check(permutation(order),
                  std::string("chain order is not a permutation: ") + c.variant);
            check(fnv(order) == c.hash,
                  std::string("chain order differs from chain_orders.py: ") + c.variant + " seed " +
                      std::to_string(c.seed));
            check(st.steps[0] + st.steps[1] + st.steps[2] + st.steps[3] + st.steps[4] == n,
                  "chain stats");
        }
        bool threw = false;
        try {
            chain_order(graph.data(), n, 16, 16, nullptr, 0, "mean", 1);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "the mean variant without candidates was accepted");

        // IVF leaf chains: 300 leaves of 128 dimensions in parents 0 to 12, where parent 11 is
        // empty, parent 9 holds one leaf and parent 10 two.
        const size_t leaves = 300, dim = 128;
        std::vector<uint32_t> parent(leaves);
        std::vector<float> reps(leaves * dim);
        for (size_t l = 0; l < leaves; ++l) {
            parent[l] = uint32_t((l * 7 + l / 3) % 9);
            for (size_t j = 0; j < dim; ++j) {
                const int64_t h =
                    (int64_t(l) * 1103 + int64_t(j) * 7919 + int64_t(l * j) * 31 + 12345) % 100003;
                reps[l * dim + j] = float(h) / 100003.0f - 0.5f;
            }
        }
        parent[296] = 9;
        parent[297] = parent[298] = 10;
        parent[299] = 12;
        const auto chain = ivf_leaf_chain(reps.data(), parent.data(), leaves, dim, "chain");
        check(permutation(chain) && fnv(chain) == 0xc0ef58670467aefdull,
              "IVF leaf chain differs from ivf_leaf_order.py");
        const auto both = ivf_leaf_chain(reps.data(), parent.data(), leaves, dim, "both");
        check(permutation(both) && fnv(both) == 0x68700607b59f43c1ull,
              "IVF leaf chain (both ends) differs from ivf_leaf_order.py");
        mars::print_line(
            "placement orders: numpy RNG, {chains} chain cases and 2 IVF leaf chains match the Python scripts",
            "chains"_a = std::size(chains));
        return 0;
    } catch (const std::exception& e) {
        mars::print_stderr("placement_order_test: {error}", "error"_a = e.what());
        return 1;
    }
}
