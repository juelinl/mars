#include "construction/placement_order.hpp"
#include <fmt/format.h>
#include <omp.h>
#include <algorithm>
#include <iterator>
#include <limits>
#include <numeric>
#include <stdexcept>

using namespace fmt::literals;

namespace mars::construction {
namespace numpy_compat {
float pairwise_sum(const float* a, size_t n) {
    // A port of numpy's pairwise_sum for float32 (float accumulators, the same blocking).
    if (n < 8) {
        float res = 0.f;
        for (size_t i = 0; i < n; ++i)
            res += a[i];
        return res;
    }
    if (n <= 128) {
        float r[8];
        for (size_t j = 0; j < 8; ++j)
            r[j] = a[j];
        size_t i = 8;
        for (; i < n - n % 8; i += 8)
            for (size_t j = 0; j < 8; ++j)
                r[j] += a[i + j];
        float res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for (; i < n; ++i)
            res += a[i];
        return res;
    }
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return pairwise_sum(a, n2) + pairwise_sum(a + n2, n - n2);
}

namespace {
// The constants of numpy's SeedSequence(entropy) with its default pool of 4 words.
constexpr uint32_t init_a = 0x43b0d7e5, mult_a = 0x931e8875, init_b = 0x8b51f9dd,
                   mult_b = 0x58f38ded, mix_mult_l = 0xca01f9dd, mix_mult_r = 0x4973f715;

uint32_t hashmix(uint32_t value, uint32_t& hash_const) {
    value ^= hash_const;
    hash_const *= mult_a;
    value *= hash_const;
    value ^= value >> 16;
    return value;
}

uint32_t mix(uint32_t x, uint32_t y) {
    uint32_t result = mix_mult_l * x - mix_mult_r * y;
    result ^= result >> 16;
    return result;
}

// SeedSequence(seed).generate_state(4, np.uint64).
void seed_state(uint64_t seed, uint64_t out[4]) {
    // numpy splits the seed into 32-bit words, least significant first.
    std::vector<uint32_t> entropy{uint32_t(seed)};
    if (seed >> 32)
        entropy.push_back(uint32_t(seed >> 32));
    uint32_t pool[4];
    uint32_t hash_const = init_a;
    for (size_t i = 0; i < 4; ++i)
        pool[i] = hashmix(i < entropy.size() ? entropy[i] : 0u, hash_const);
    for (size_t s = 0; s < 4; ++s)
        for (size_t d = 0; d < 4; ++d)
            if (s != d)
                pool[d] = mix(pool[d], hashmix(pool[s], hash_const));
    for (size_t s = 4; s < entropy.size(); ++s)
        for (size_t d = 0; d < 4; ++d)
            pool[d] = mix(pool[d], hashmix(entropy[s], hash_const));
    uint32_t words[8];
    uint32_t hb = init_b;
    for (size_t i = 0; i < 8; ++i) {
        uint32_t v = pool[i % 4];
        v ^= hb;
        hb *= mult_b;
        v *= hb;
        v ^= v >> 16;
        words[i] = v;
    }
    for (size_t i = 0; i < 4; ++i)
        out[i] = uint64_t(words[2 * i]) | uint64_t(words[2 * i + 1]) << 32;
}

constexpr unsigned __int128 pcg_multiplier =
    (unsigned __int128)(2549297995355413924ULL) << 64 | (unsigned __int128)(4865540595714422341ULL);
}  // namespace

pcg64::pcg64(uint64_t seed) {
    uint64_t s[4];
    seed_state(seed, s);
    const unsigned __int128 initstate = (unsigned __int128)s[0] << 64 | s[1];
    const unsigned __int128 initseq = (unsigned __int128)s[2] << 64 | s[3];
    state_ = 0;
    inc_ = initseq << 1 | 1;
    state_ = state_ * pcg_multiplier + inc_;
    state_ += initstate;
    state_ = state_ * pcg_multiplier + inc_;
}

uint64_t pcg64::next64() {
    state_ = state_ * pcg_multiplier + inc_;
    const uint64_t x = uint64_t(state_ >> 64) ^ uint64_t(state_);
    const unsigned rot = unsigned(state_ >> 122);
    return (x >> rot) | (x << ((64 - rot) & 63));
}

double pcg64::next_double() {
    return double(next64() >> 11) * (1.0 / 9007199254740992.0);
}

std::vector<uint32_t> random_order(size_t n, uint64_t seed, size_t* ties) {
    std::vector<double> r(n);
    pcg64 g(seed);
    for (auto& v : r)
        v = g.next_double();
    std::vector<uint32_t> order(n);
    std::iota(order.begin(), order.end(), 0u);
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return r[a] != r[b] ? r[a] < r[b] : a < b;
    });
    if (ties) {
        *ties = 0;
        for (size_t i = 1; i < n; ++i)
            *ties += r[order[i]] == r[order[i - 1]];
    }
    return order;
}
}  // namespace numpy_compat

std::string chain_stats::json() const {
    static const char* kinds[] = {"neighbour", "backtrack", "twohop", "mean", "random"};
    std::string fractions;  // per kind, the fraction of positions it reached
    for (size_t i = 0; i < 5; ++i)
        fmt::format_to(std::back_inserter(fractions),
                       R"({comma}"{kind}": {fraction:g})",
                       "comma"_a = i ? ", " : "",
                       "kind"_a = kinds[i],
                       "fraction"_a = docs ? double(steps[i]) / double(docs) : 0.0);
    return fmt::format(R"({{"docs": {docs}, "steps": {{{fractions}}}, "restarts": {restarts}, )"
                       R"("restart_ties": {restart_ties}, )"
                       R"("graph_adjacent_fraction": {graph_adjacent_fraction:g}}})",
                       "docs"_a = docs,
                       "fractions"_a = fractions,
                       "restarts"_a = steps[4],
                       "restart_ties"_a = restart_ties,
                       "graph_adjacent_fraction"_a = graph_adjacent_fraction);
}

std::vector<uint32_t> chain_order(const uint32_t* nb,
                                  size_t n,
                                  size_t width,
                                  size_t k,
                                  const uint32_t* cand,
                                  size_t cand_width,
                                  const std::string& variant,
                                  uint64_t seed,
                                  chain_stats* stats,
                                  int64_t first) {
    static const char* variants[] = {"base", "twohop", "mean", "twohop+mean", "dfs", "dfs+mean"};
    if (std::find(std::begin(variants), std::end(variants), variant) == std::end(variants))
        throw std::invalid_argument(
            "chain variant must be base, twohop, mean, twohop+mean, dfs or dfs+mean");
    if (k == 0 || k > width)
        throw std::invalid_argument("chain: k must be 1..graph width");
    if (first >= int64_t(n))
        throw std::invalid_argument("chain: first item out of range");
    const bool twohop = variant.find("twohop") != std::string::npos,
               mean = variant.find("mean") != std::string::npos, dfs = variant.rfind("dfs", 0) == 0;
    if (mean && (!cand || !cand_width))
        throw std::invalid_argument("chain: the mean variants need the candidates");
    for (size_t i = 0; i < n * width; ++i)
        if (nb[i] >= n)
            throw std::invalid_argument("chain: graph id out of range");
    if (mean)
        for (size_t i = 0; i < n * cand_width; ++i)
            if (cand[i] >= n)
                throw std::invalid_argument("chain: candidate id out of range");

    enum {
        neighbour,
        backtrack,
        two_hop,
        mean_step,
        random_step
    };

    size_t ties = 0;
    const auto restart = numpy_compat::random_order(n, seed, &ties);  // the restart order
    std::vector<uint8_t> visited(n, 0), kind(n);
    std::vector<uint32_t> order(n), nxt(dfs ? n : 0, 0), stack(dfs ? n : 0);
    size_t top = 0, r = 0;
    auto row = [&](size_t v) {
        return nb + v * width;
    };
    auto first_unvisited = [&](const uint32_t* ids, size_t count) -> int64_t {
        for (size_t j = 0; j < count; ++j)
            if (!visited[ids[j]])
                return ids[j];
        return -1;
    };
    int64_t tail = -1;
    for (size_t p = 0; p < n; ++p) {
        int64_t w = -1;
        int how = random_step;
        if (tail >= 0) {
            w = first_unvisited(row(size_t(tail)), k);
            how = neighbour;
            if (w < 0 && twohop)
                for (size_t j = 0; j < k; ++j) {
                    w = first_unvisited(row(row(size_t(tail))[j]), k);
                    if (w >= 0) {
                        how = two_hop;
                        break;
                    }
                }
            if (w < 0 && mean) {
                w = first_unvisited(cand + size_t(tail) * cand_width, cand_width);
                how = mean_step;
            }
            if (w < 0 && dfs) {
                while (top > 0) {
                    const uint32_t c = stack[top - 1];
                    while (nxt[c] < k && visited[row(c)[nxt[c]]])
                        ++nxt[c];
                    if (nxt[c] < k) {
                        w = row(c)[nxt[c]];
                        how = backtrack;
                        break;
                    }
                    --top;
                }
            }
        }
        if (w < 0 && p == 0 && first >= 0)
            w = first;
        if (w < 0) {
            while (visited[restart[r]])
                ++r;
            w = restart[r];
            how = random_step;
        }
        visited[size_t(w)] = 1;
        order[p] = uint32_t(w);
        kind[p] = uint8_t(how);
        tail = w;
        if (dfs)
            stack[top++] = uint32_t(w);
    }
    if (stats) {
        *stats = {};
        stats->docs = n;
        stats->restart_ties = ties;
        for (size_t p = 0; p < n; ++p)
            ++stats->steps[kind[p]];
        size_t adjacent = 0;
        for (size_t p = 0; p + 1 < n; ++p) {
            const uint32_t* nbrs = row(order[p]);
            adjacent += std::find(nbrs, nbrs + k, order[p + 1]) != nbrs + k;
        }
        stats->graph_adjacent_fraction = n > 1 ? double(adjacent) / double(n - 1) : 0.0;
    }
    return order;
}

namespace {
// ((x - x[from]) ** 2).sum(1) in numpy's rounding for every row still `left`, +inf for the others.
void squared_distances(const float* x,
                       size_t m,
                       size_t dim,
                       size_t from,
                       const std::vector<uint8_t>& left,
                       std::vector<float>& out,
                       std::vector<float>& scratch) {
    out.resize(m);
    scratch.resize(dim);
    const float* c = x + from * dim;
    for (size_t i = 0; i < m; ++i) {
        if (!left[i]) {
            out[i] = std::numeric_limits<float>::infinity();
            continue;
        }
        const float* row = x + i * dim;
        for (size_t j = 0; j < dim; ++j) {
            const float diff = row[j] - c[j];
            scratch[j] = diff * diff;
        }
        out[i] = numpy_compat::pairwise_sum(scratch.data(), dim);
    }
}

size_t argmin(const std::vector<float>& d) {  // np.argmin: the first minimum
    size_t best = 0;
    for (size_t i = 1; i < d.size(); ++i)
        if (d[i] < d[best])
            best = i;
    return best;
}

// The greedy nearest-unvisited chain from the first point, run as chain_order's walk over the
// complete graph. Each point's row lists all others by squared distance, ties by lower index as
// np.argmin breaks them, so the most similar unvisited neighbour is the nearest unvisited point.
std::vector<uint32_t> chain_from_tail(const float* x, size_t m, size_t dim) {
    if (m <= 1)
        return std::vector<uint32_t>(m, 0);
    std::vector<uint32_t> rows(m * (m - 1)), idx(m);
    const std::vector<uint8_t> all(m, 1);
    std::vector<float> d, scratch;
    for (size_t i = 0; i < m; ++i) {
        squared_distances(x, m, dim, i, all, d, scratch);
        std::iota(idx.begin(), idx.end(), 0u);
        std::stable_sort(
            idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return d[a] < d[b]; });
        size_t c = 0;
        for (uint32_t j : idx)
            if (j != i)
                rows[i * (m - 1) + c++] = j;
    }
    return chain_order(rows.data(), m, m - 1, m - 1, nullptr, 0, "base", 0, nullptr, 0);
}

// A chain grown at both ends from the first point: the unvisited point nearest to either end joins
// that end. It joins the head only when strictly nearer to it, so ties go to the tail.
std::vector<uint32_t> chain_both_ends(const float* x, size_t m, size_t dim) {
    if (m < 3) {
        std::vector<uint32_t> order(m);
        std::iota(order.begin(), order.end(), 0u);
        return order;
    }
    std::vector<uint8_t> all(m, 1), left(m, 1);
    left[0] = 0;
    std::vector<uint32_t> front, back{0};
    std::vector<float> dh, dt, scratch;
    squared_distances(x, m, dim, 0, all, dh, scratch);  // every row; placed ones masked below
    dt = dh;
    for (size_t step = 1; step < m; ++step) {
        for (size_t i = 0; i < m; ++i)
            if (!left[i])
                dh[i] = dt[i] = std::numeric_limits<float>::infinity();
        const size_t ih = argmin(dh), it = argmin(dt);
        if (dh[ih] < dt[it]) {
            front.push_back(uint32_t(ih));
            left[ih] = 0;
            squared_distances(x, m, dim, ih, all, dh, scratch);
        } else {
            back.push_back(uint32_t(it));
            left[it] = 0;
            squared_distances(x, m, dim, it, all, dt, scratch);
        }
    }
    std::vector<uint32_t> order(front.rbegin(), front.rend());
    order.insert(order.end(), back.begin(), back.end());
    return order;
}
}  // namespace

std::vector<uint32_t> ivf_leaf_chain(const float* reps,
                                     const uint32_t* leaf_parent,
                                     size_t leaves,
                                     size_t dim,
                                     const std::string& mode) {
    if (mode != "chain" && mode != "both")
        throw std::invalid_argument(
            "IVF leaf chain mode must be chain or both (the 2-opt modes are not ported)");
    if (!leaves)
        return {};
    const size_t parents = size_t(*std::max_element(leaf_parent, leaf_parent + leaves)) + 1;
    // np.argsort(parent, kind="stable"): the leaves grouped by parent, ascending id within one.
    std::vector<size_t> bounds(parents + 1, 0);
    for (size_t l = 0; l < leaves; ++l)
        ++bounds[leaf_parent[l] + 1];
    for (size_t p = 0; p < parents; ++p)
        bounds[p + 1] += bounds[p];
    std::vector<uint32_t> by_parent(leaves);
    {
        std::vector<size_t> fill(bounds.begin(), bounds.end() - 1);
        for (size_t l = 0; l < leaves; ++l)
            by_parent[fill[leaf_parent[l]]++] = uint32_t(l);
    }
    std::vector<uint32_t> order(leaves);
#pragma omp parallel
    {
        std::vector<float> x;
#pragma omp for schedule(dynamic, 1)
        for (size_t p = 0; p < parents; ++p) {
            const size_t m = bounds[p + 1] - bounds[p];
            if (!m)
                continue;
            const uint32_t* ids = by_parent.data() + bounds[p];
            x.resize(m * dim);
            for (size_t i = 0; i < m; ++i)
                std::copy_n(reps + size_t(ids[i]) * dim, dim, x.data() + i * dim);
            const auto local = mode == "both" ? chain_both_ends(x.data(), m, dim)
                                              : chain_from_tail(x.data(), m, dim);
            for (size_t i = 0; i < m; ++i)
                order[bounds[p] + i] = ids[local[i]];
        }
    }
    return order;
}
}  // namespace mars::construction
