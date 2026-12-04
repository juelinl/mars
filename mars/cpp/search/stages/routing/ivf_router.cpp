// The int8 IVF router (ivf_router.hpp): loading the router_leaves tier into 16-leaf blocks, and
// routing a query's tokens.
#include "search/stages/routing/ivf_router.hpp"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <limits>
#include <utility>
#include "search/stages/routing/ivf_router_builder.hpp"
#include "search/stages/routing/rabitq_ivf_builder.hpp"

namespace mars::search {
namespace {
using clock_type = std::chrono::steady_clock;

double since(clock_type::time_point t) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t).count();
}

// Reads a router tier file, failing on a short read.
struct reader {
    std::ifstream in;
    std::string path;
    size_t bytes = 0;

    explicit reader(const std::string& p) : in(p, std::ios::binary), path(p) {
        if (!in)
            throw std::runtime_error("cannot open IVF router tier " + p);
        in.seekg(0, std::ios::end);
        bytes = size_t(in.tellg());
        in.seekg(0);
    }

    template <class T>
    void read(T* out, size_t count) {
        in.read(reinterpret_cast<char*>(out), std::streamsize(count * sizeof(T)));
        if (!in)
            throw std::runtime_error("truncated IVF router tier " + path);
    }
};
}  // namespace

int ivf_router::format_of(const std::string& path) {
    reader r(path);
    char magic[sizeof(kIvfRouterMagic)];
    r.read(magic, sizeof(magic));
    if (!std::memcmp(magic, kIvfRouterMagic, sizeof(magic)))
        return 2;
    if (!std::memcmp(magic, kIvfRouterMagicV1, sizeof(magic)))
        return 1;
    throw std::invalid_argument("not an IVF router (router_leaves) tier: " + path);
}

ivf_router::ivf_router(const std::string& path, const std::string& rabitq_router) {
    format_ = format_of(path);
    reader r(path);
    r.in.seekg(sizeof(kIvfRouterMagic));
    uint64_t header[3];
    r.read(header, 3);
    const size_t n = header[0], dim = header[1], clusters = header[2];
    if (!n || n >= (size_t(1) << 32) || !dim || dim % 64 || !clusters ||
        clusters >= (size_t(1) << 32))
        throw std::invalid_argument(
            "IVF router tier: leaves < 2^32, dimension % 64 == 0, parents > 0: " + path);
    leaves_ = n;
    dim_ = dim;
    // The coarse layer and the buckets: leaf ids grouped by parent (`ids`, `sizes`). Per-leaf
    // arrays are in that grouped order (format 2) or in leaf id order (format 1); `at` below is
    // the per-leaf index of grouping entry j.
    std::vector<float> centroids;
    std::vector<uint64_t> sizes;
    std::vector<uint32_t> ids, parent;
    if (format_ == 2) {
        if (r.bytes !=
            sizeof(kIvfRouterMagic) + 24 + clusters * dim * 4 + clusters * 8 + n * 16 + n * dim)
            throw std::runtime_error("IVF router tier size does not match its header: " + path);
        centroids.resize(clusters * dim);
        r.read(centroids.data(), centroids.size());
        sizes.resize(clusters);
        r.read(sizes.data(), clusters);
        ids.resize(n);
        r.read(ids.data(), n);
    } else {
        if (r.bytes != sizeof(kIvfRouterMagicV1) + 24 + n * 16 + n * dim)
            throw std::runtime_error("IVF router tier size does not match its header: " + path);
        if (rabitq_router.empty())
            throw std::invalid_argument(
                "IVF router tier format 1 (int8-residual) takes its buckets from the bundle's RaBitQ router "
                "file, which is missing; rebuild the tier (layout sq8): " +
                path);
        auto buckets = read_rabitq_router_buckets(rabitq_router);
        if (buckets.points != n || buckets.dim != dim || buckets.clusters != clusters)
            throw std::invalid_argument(
                "router leaf tier does not match the router (leaves, dimension, parents): " + path);
        centroids = std::move(buckets.centroids);
        sizes = std::move(buckets.sizes);
        ids = std::move(buckets.ids);
        parent.resize(n);
        r.read(parent.data(), n);
    }
    // ids: a permutation of the leaves, grouped as `sizes` says.
    {
        size_t total = 0;
        for (auto s : sizes) {
            if (s > n - total)
                throw std::runtime_error("invalid IVF router bucket sizes: " + path);
            total += s;
        }
        if (total != n)
            throw std::runtime_error("invalid IVF router bucket sizes: " + path);
        std::vector<bool> seen(n, false);
        for (uint32_t id : ids) {
            if (id >= n || seen[id])
                throw std::runtime_error("invalid leaf ids in IVF router tier: " + path);
            seen[id] = true;
        }
    }
    std::vector<float> scale(n), norm2(n), coarse_dot(n);
    r.read(scale.data(), n);
    r.read(norm2.data(), n);
    r.read(coarse_dot.data(), n);
    std::vector<int8_t> codes(n * dim);
    r.read(codes.data(), codes.size());
    coarse_ = ivf_coarse(std::move(centroids), clusters, dim);
    sizes_.assign(sizes.begin(), sizes.end());
    first_slot_.assign(clusters + 1, 0);
    for (size_t c = 0; c < clusters; ++c)
        first_slot_[c + 1] = first_slot_[c] + (sizes_[c] + 15) / 16 * 16;
    const size_t slots = first_slot_[clusters];
    leaf_codes_.assign(slots * dim, 0);
    leaf_sums_.assign(slots, 0);
    leaf_add_.assign(slots, 0);
    leaf_scale_.assign(slots, 0);
    leaf_ids_.assign(slots, 0);
    // Buckets fill disjoint slots, so they are filled on all threads. Bucket c's leaves are entries
    // [first[c], first[c + 1]) of `ids`.
    std::vector<size_t> first(clusters + 1, 0);
    for (size_t c = 0; c < clusters; ++c)
        first[c + 1] = first[c] + sizes_[c];
    std::atomic<bool> parents_differ{false};
#pragma omp parallel for schedule(dynamic, 256)
    for (size_t c = 0; c < clusters; ++c)
        for (size_t i = 0, j = first[c]; i < sizes_[c]; ++i, ++j) {
            const uint32_t id = ids[j];
            const size_t at = format_ == 2 ? j : id;
            if (format_ == 1 && parent[id] != c) {
                parents_differ.store(true, std::memory_order_relaxed);
                break;
            }
            const size_t slot = first_slot_[c] + i, block = slot / 16, lane = slot % 16;
            int8_t* out = leaf_codes_.data() + block * kernels::leaf_int8::block_bytes(dim);
            int32_t sum = 0;
            for (size_t d = 0; d < dim; ++d) {
                const int8_t v = codes[at * dim + d];
                out[(d / 4) * 64 + lane * 4 + d % 4] = v;
                sum += v;
            }
            leaf_sums_[slot] = sum;
            leaf_add_[slot] = norm2[at] + 2 * coarse_dot[at];
            leaf_scale_[slot] = scale[at];
            leaf_ids_[slot] = id;
        }
    if (parents_differ)
        throw std::invalid_argument("router leaf tier parents differ from the router's buckets");
}

void ivf_router::set_leaf_kernel(kernels::leaf_int8::kernel kernel) {
    if (!kernels::leaf_int8::available(kernel))
        throw std::invalid_argument(std::string("router leaf kernel ") +
                                    kernels::leaf_int8::name(kernel) +
                                    " is not available on this CPU");
    leaf_kernel_ = kernel;
}

size_t ivf_router::bytes() const {
    return leaf_codes_.size() + leaf_sums_.size() * 4 + leaf_add_.size() * 4 +
           leaf_scale_.size() * 4 + leaf_ids_.size() * 4 +
           (sizes_.size() + first_slot_.size()) * sizeof(size_t) + coarse_.centroids().size() * 4;
}

namespace {
// One worker's per-token candidates (distance <= the token's running k-th), kept across queries.
struct leaf_worker {
    std::vector<float> distance;  // token t's candidates at [t * capacity, ...)
    std::vector<uint32_t> id;
    std::array<uint32_t, 32> count{};   // per token: candidates held
    std::array<float, 32> threshold{};  // per token: the running k-th distance
    size_t capacity = 0;
    aligned_vector_64<int32_t> scores;
    std::vector<std::pair<float, uint32_t>> sort;

    // Room for about 4k candidates per token, plus 16 free lanes for a full-vector store.
    void reset(size_t k) {
        capacity = (4 * k + 31) / 16 * 16 + 16;
        if (distance.size() < 32 * capacity) {
            distance.resize(32 * capacity);
            id.resize(32 * capacity);
        }
        count.fill(0);
        threshold.fill(std::numeric_limits<float>::infinity());
    }

    // Keeps token t's k nearest by (distance, id); the threshold becomes the k-th distance.
    void shrink(size_t t, size_t k) {
        float* d = distance.data() + t * capacity;
        uint32_t* ids = id.data() + t * capacity;
        sort.resize(count[t]);
        for (size_t i = 0; i < count[t]; ++i)
            sort[i] = {d[i], ids[i]};
        std::nth_element(sort.begin(), sort.begin() + (k - 1), sort.end());
        for (size_t i = 0; i < k; ++i)
            d[i] = sort[i].first, ids[i] = sort[i].second;
        count[t] = uint32_t(k);
        threshold[t] = sort[k - 1].first;
    }
};

// A team's per-query routing state, kept across queries.
struct int8_query {
    kernels::leaf_int8::query_rows rows;
    std::vector<int32_t> slot;  // per bucket: index in `visited`, or -1

    // A visited coarse bucket: its id, its probing tokens (mask) and their ||q_t - c||^2 (gadd).
    struct bucket {
        uint32_t id, mask;
        std::array<float, 32> gadd;
    };

    std::vector<bucket> visited;

    // Leaf scoring work: blocks [begin, end) of visited bucket `bucket`.
    struct task {
        uint32_t bucket, begin, end;
    };

    std::vector<task> tasks;
    std::vector<ivf_coarse::pick> picks;
};

// Estimated cost of scoring one 16-leaf block for a bucket's probing tokens. The AMX kernel
// computes each 16-token half that has a probing token as two tile products, the dominant part,
// which does not depend on the token count. Then each probing token converts, compares and keeps
// its 16 distances.
constexpr uint32_t half_cost = 5, token_cost = 1;

uint32_t block_cost(uint32_t mask) {
    return half_cost * (uint32_t((mask & 0xffffu) != 0) + uint32_t((mask >> 16) != 0)) +
           token_cost * uint32_t(__builtin_popcount(mask));
}
}  // namespace

void ivf_router::search(const exec::team& team,
                        const float* rotated,
                        size_t nq,
                        size_t k,
                        size_t probes,
                        std::vector<std::vector<size_t>>& routes,
                        profile* out,
                        std::vector<std::vector<float>>* distances) const {
    namespace leaf = kernels::leaf_int8;
    if (!nq || nq > leaf::max_tokens || !k || k > leaves_ || !probes)
        throw std::invalid_argument("invalid IVF routing request");
    const size_t clusters = coarse_.clusters();
    probes = std::min(probes, clusters);
    profile p;
    const auto start = clock_type::now();
    const size_t dim = dim_;
    auto& s = team.shared<int8_query>();
    // 1. Coarse: each token's buckets with ||q - c||^2.
    coarse_.select(team, rotated, nq, probes, ivf_coarse::distance::squared, s.picks, p);
    p.coarse_ms = since(start);
    // The query's tokens as int8, scale max |q| / 127 per token.
    std::array<float, 32> qscale{};
    s.rows.resize(dim, nq);
    for (size_t t = 0; t < nq; ++t) {
        const float* row = rotated + t * dim;
        float top = 0;
        for (size_t d = 0; d < dim; ++d)
            top = std::max(top, std::fabs(row[d]));
        qscale[t] = top / 127.0f;
        const float inv = top > 0 ? 127.0f / top : 0.0f;
        for (size_t d = 0; d < dim; ++d) {
            const int8_t v = int8_t(std::clamp(std::nearbyint(row[d] * inv), -127.0f, 127.0f));
            s.rows.s8[t * dim + d] = v;
            s.rows.u8[t * dim + d] = uint8_t(int(v) + 128);
        }
    }
    // 2. Distinct buckets in first-visit order by rank, each with its probing tokens and their
    // ||q - c||^2.
    if (s.slot.size() != clusters)
        s.slot.assign(clusters, -1);
    s.visited.clear();
    for (size_t r = 0; r < probes; ++r)
        for (size_t t = 0; t < nq; ++t) {
            const auto& pick = s.picks[t * probes + r];
            int32_t& slot = s.slot[pick.id];
            if (slot < 0) {
                slot = int32_t(s.visited.size());
                s.visited.push_back({pick.id, 0, {}});
            }
            auto& b = s.visited[size_t(slot)];
            b.mask |= 1u << t;
            b.gadd[t] = pick.distance;
            p.candidates += sizes_[pick.id];
        }
    for (const auto& b : s.visited) {
        s.slot[b.id] = -1;
        p.distinct_leaves += sizes_[b.id];
    }
    p.distinct_buckets = s.visited.size();
    for (size_t w = 0; w < team.size(); ++w)
        team.local<leaf_worker>(w).reset(k);
    // Balanced leaf work: buckets differ widely in size and are probed by 1 to 32 tokens, so one
    // bucket can cost tens of times another. With several workers, split each bucket into block
    // ranges of about equal estimated cost, about four tasks per worker in all, so the dynamic loop
    // ends evenly. Results do not depend on the split: each token keeps its k nearest by
    // (distance, id) over all workers.
    s.tasks.clear();
    if (team.size() == 1) {
        for (size_t i = 0; i < s.visited.size(); ++i)
            s.tasks.push_back({uint32_t(i), 0, uint32_t((sizes_[s.visited[i].id] + 15) / 16)});
    } else {
        uint64_t total = 0;
        for (const auto& b : s.visited)
            total += uint64_t((sizes_[b.id] + 15) / 16) * block_cost(b.mask);
        const uint64_t target = std::max<uint64_t>(1, total / (4 * team.size()));
        for (size_t i = 0; i < s.visited.size(); ++i) {
            const uint32_t blocks = uint32_t((sizes_[s.visited[i].id] + 15) / 16);
            const uint64_t cost = uint64_t(blocks) * block_cost(s.visited[i].mask);
            const uint32_t pieces =
                uint32_t(std::clamp<uint64_t>((cost + target - 1) / target, 1, blocks));
            for (uint32_t j = 0; j < pieces; ++j)
                s.tasks.push_back({uint32_t(i), blocks * j / pieces, blocks * (j + 1) / pieces});
        }
    }
    p.prepare_ms = since(start);
    // 3. Scores of every visited bucket for all its tokens; each probing token keeps its
    // candidates.
    const auto leaf_start = clock_type::now();
    team.for_each(s.tasks.size(), [&](size_t i, size_t worker) {
        const auto& task = s.tasks[i];
        const auto& b = s.visited[task.bucket];
        auto& w = team.local<leaf_worker>(worker);
        const size_t n = sizes_[b.id], first = first_slot_[b.id] + size_t(task.begin) * 16,
                     blocks = task.end - task.begin;
        if (w.scores.size() < blocks * 512)
            w.scores.resize(blocks * 512);
        leaf::scores(leaf_kernel_,
                     s.rows,
                     leaf_codes_.data() + first * dim,
                     leaf_sums_.data() + first,
                     blocks,
                     b.mask,
                     w.scores.data());
        // Per 16-leaf block (lane l = leaf l), the leaves' factors and ids are loaded once. Then
        // for each probing token t, its 16 int32 scores (row t of the block's 32 x 16 output)
        // become distances, a lane-mask compare with t's threshold keeps the candidates, and a
        // compress appends them to t's buffer, all without a per-leaf branch.
        for (size_t bi = 0; bi < blocks; ++bi) {
            const size_t slot = first + bi * 16,
                         valid = std::min<size_t>(16, n - (task.begin + bi) * 16);
            // The bucket's last block may hold fewer than 16 leaves: `lanes` limits the compare to
            // the real ones.
            const __mmask16 lanes = __mmask16((1u << valid) - 1);
            const __m512 add = _mm512_loadu_ps(leaf_add_.data() + slot),
                         scale = _mm512_loadu_ps(leaf_scale_.data() + slot);
            const __m512i ids = _mm512_loadu_si512(leaf_ids_.data() + slot);
            // Each set bit of the mask, lowest first, is a probing token.
            for (uint32_t m = b.mask; m; m &= m - 1) {
                const size_t t = size_t(__builtin_ctz(m));
                const __m512 score =
                    _mm512_cvtepi32_ps(_mm512_loadu_si512(w.scores.data() + (bi * 32 + t) * 16));
                // ||q - c||^2 + ||r||^2 + 2 <c, r> - 2 s_q s_r <q8, r8>, where gadd is
                // ||q - c||^2 for token t, and add = ||r||^2 + 2 <c, r> and scale = s_r per leaf
                // lane.
                const __m512 dist =
                    _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(-2.0f * qscale[t]), scale),
                                    score,
                                    _mm512_add_ps(_mm512_set1_ps(b.gadd[t]), add));
                const __mmask16 keep = _mm512_mask_cmp_ps_mask(
                    lanes, dist, _mm512_set1_ps(w.threshold[t]), _CMP_LE_OQ);
                if (!keep)
                    continue;
                const size_t at = t * w.capacity + w.count[t];
                // Register compress and a full store, since memory compress-stores are slow; the
                // buffer keeps 16 free lanes for it. maskz_compress packs the kept lanes into the
                // low lanes in lane order (zeros above). All 16 are stored and count advances by
                // the kept number, so the next append overwrites the zeros. A buffer with fewer
                // than 16 free slots is cut to its k nearest (shrink), and their k-th distance is
                // the new threshold.
                _mm512_storeu_ps(w.distance.data() + at, _mm512_maskz_compress_ps(keep, dist));
                _mm512_storeu_si512(w.id.data() + at, _mm512_maskz_compress_epi32(keep, ids));
                w.count[t] += uint32_t(__builtin_popcount(keep));
                if (w.count[t] + 16 > w.capacity)
                    w.shrink(t, k);
            }
        }
    });
    p.leaf_ms = since(leaf_start);
    // 4. Per token: the k nearest of all workers' candidates by (distance, id), farthest first.
    const auto pick_start = clock_type::now();
    routes.assign(nq, {});
    if (distances)
        distances->assign(nq, {});
    team.for_each(nq, [&](size_t t, size_t) {
        std::vector<std::pair<float, uint32_t>> all;
        for (size_t w = 0; w < team.size(); ++w) {
            const auto& lw = team.local<leaf_worker>(w);
            for (size_t i = 0; i < lw.count[t]; ++i)
                all.push_back({lw.distance[t * lw.capacity + i], lw.id[t * lw.capacity + i]});
        }
        const size_t keep = std::min(k, all.size());
        // (distance, id) is a strict order, since a leaf is scored once per token: select, then
        // sort the k kept.
        if (keep && keep < all.size())
            std::nth_element(all.begin(), all.begin() + (keep - 1), all.end());
        std::sort(all.begin(), all.begin() + keep);
        auto& route = routes[t];
        route.reserve(keep);
        for (size_t j = keep; j > 0; --j)
            route.push_back(all[j - 1].second);
        if (distances)
            for (size_t j = keep; j > 0; --j)
                (*distances)[t].push_back(all[j - 1].first);
    });
    p.select_ms = since(pick_start);
    if (out)
        *out = p;
}
}  // namespace mars::search
