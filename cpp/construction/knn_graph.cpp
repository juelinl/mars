// The kNN graph build (knn_graph.hpp) and the portable Chamfer scorer. This file is compiled
// without the SIMD scorers' instruction sets, which live in knn_kernels.cpp and knn_lut.cpp, so it
// runs on any CPU.
#include "construction/knn_graph.hpp"
#include <fmt/format.h>
#include <omp.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>
#include "construction/knn_kernels.hpp"
#include "construction/mean_nndescent.hpp"
#include "core/log.hpp"
#include "kernels/chamfer/corpus.hpp"

using namespace fmt::literals;

namespace mars::construction {
namespace knn_detail {
namespace {
using namespace mars::kernels::chamfer;

// The scalar popcount scorer. It gives the scores of chamfer_one_bit_avx512 bit for bit: the same
// integer D - 2 hamming, float products and maxima in the same order.
class portable_scorer final : public pair_scorer {
public:
    portable_scorer(const corpus& input, size_t max_padded)
        : corpus_(input), xbuf_(max_padded), ybuf_(max_padded) {}

    void anchor(size_t) override {}

    float score(size_t x, size_t y) override {
        const size_t lx = corpus_.length[x], ly = corpus_.length[y], sx = corpus_.first_token[x],
                     sy = corpus_.first_token[y];
        float* xmax = xbuf_.data();
        float* ymax = ybuf_.data();
        const float neg = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < ly; ++j)
            ymax[j] = neg;
        for (size_t i = 0; i < lx; ++i) {
            const size_t a = sx + i;
            const uint64_t alo = corpus_.signs_low[a], ahi = corpus_.signs_high[a];
            const float ga = corpus_.inverse_gamma[a];
            float best = neg;
            for (size_t j = 0; j < ly; ++j) {
                const int h = __builtin_popcountll(alo ^ corpus_.signs_low[sy + j]) +
                              __builtin_popcountll(ahi ^ corpus_.signs_high[sy + j]);
                const float score = float(int(corpus_.dim) - 2 * h) *
                                    (ga * (corpus_.inverse_gamma[sy + j] / float(corpus_.dim)));
                best = best > score ? best : score;
                ymax[j] = ymax[j] > score ? ymax[j] : score;
            }
            xmax[i] = best;
        }
        float a = 0, b = 0;
        for (size_t i = 0; i < lx; ++i)
            a += xmax[i];
        for (size_t j = 0; j < ly; ++j)
            b += ymax[j];
        return 0.5f * (a / float(lx) + b / float(ly));
    }

private:
    const corpus& corpus_;
    std::vector<float> xbuf_, ybuf_;
};
}  // namespace

const char* kernel_name(chamfer_kernel k) {
    return k == chamfer_kernel::kAmx      ? "amx-int8"
           : k == chamfer_kernel::kAvx512 ? "avx512-popcount"
           : k == chamfer_kernel::kLut    ? "avx512-lut"
                                          : "portable";
}

chamfer_kernel best_kernel() {
    for (auto k : {chamfer_kernel::kAmx, chamfer_kernel::kAvx512, chamfer_kernel::kLut})
        if (kernel_available(k))
            return k;
    return chamfer_kernel::kPortable;
}

void transpose_codes(corpus& input) {
    size_t padded = 0;
    for (size_t d = 0; d < input.docs; ++d)
        padded = std::max(padded, input.first_token[d] + (input.length[d] + 15) / 16 * 16);
    input.transposed_codes.assign(padded * 16 + 64, 0);
#pragma omp parallel for schedule(dynamic, 1024)
    for (size_t d = 0; d < input.docs; ++d) {
        const size_t lp = (input.length[d] + 15) / 16 * 16;
        uint8_t* out = input.transposed_codes.data() + input.first_token[d] * 16;
        for (size_t t = 0; t < input.length[d]; ++t) {
            const uint64_t w[2] = {input.signs_low[input.first_token[d] + t],
                                   input.signs_high[input.first_token[d] + t]};
            for (size_t j = 0; j < 16; ++j)
                out[j * lp + t] = uint8_t(w[j / 8] >> (8 * (j % 8)));
        }
    }
}

std::unique_ptr<pair_scorer> make_scorer(const corpus& input,
                                         chamfer_kernel kernel,
                                         size_t max_padded) {
    if (kernel == chamfer_kernel::kPortable)
        return std::make_unique<portable_scorer>(input, max_padded);
    if (kernel == chamfer_kernel::kLut)
        return make_lut_scorer(input, max_padded);
    return make_simd_scorer(input, kernel == chamfer_kernel::kAmx, max_padded);
}
}  // namespace knn_detail

namespace {
using namespace mars::kernels::chamfer;
using knn_detail::pair_scorer;
using clock_type = std::chrono::steady_clock;

double since(clock_type::time_point t) {
    return std::chrono::duration<double>(clock_type::now() - t).count();
}

// Resident memory of this process (GiB): current (VmRSS) and peak (VmHWM).
std::pair<double, double> memory_gib() {
    std::ifstream status("/proc/self/status");
    double rss = 0, hwm = 0;
    for (std::string line; std::getline(status, line);) {
        if (line.rfind("VmRSS:", 0) == 0)
            rss = std::stod(line.substr(6)) / 1048576.0;
        if (line.rfind("VmHWM:", 0) == 0)
            hwm = std::stod(line.substr(6)) / 1048576.0;
    }
    return {rss, hwm};
}

inline bool better(const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
    return a.first != b.first ? a.first > b.first : a.second < b.second;
}

// The build's log: a head of build facts, per-stage records and per-iteration records.
struct knn_log {
    std::string head;  // members, each followed by ", "
    std::vector<std::string> stages, iterations;

    std::string json() const {
        // Each record on its own line, two spaces in.
        auto records = [](const std::vector<std::string>& items) {
            std::string out;
            for (size_t i = 0; i < items.size(); ++i)
                out += (i ? ",\n  " : "\n  ") + items[i];
            return out;
        };
        return fmt::format("{{{head}\"stages\": [{stages}],\n\"iterations\": [{iterations}]}}",
                           "head"_a = head,
                           "stages"_a = records(stages),
                           "iterations"_a = records(iterations));
    }

    void stage(const char* name, double seconds) {
        const auto [rss, hwm] = memory_gib();
        stages.push_back(
            fmt::format(R"({{"stage": "{stage}", "seconds": {seconds:.3f}, "rss_gib": {rss:.2f}, )"
                        R"("peak_gib": {peak:.2f}}})",
                        "stage"_a = name,
                        "seconds"_a = seconds,
                        "rss"_a = rss,
                        "peak"_a = hwm));
        log_progress("{stage:<12} {seconds:8.1f} s  rss {rss:6.2f} GiB  peak {peak:6.2f} GiB",
                     "stage"_a = name,
                     "seconds"_a = seconds,
                     "rss"_a = rss,
                     "peak"_a = hwm);
    }
};

// The corpus layout from the document lengths, each document padded to a multiple of 16 tokens.
// tok_start: each document's first token in the unpadded order.
struct corpus_layout {
    std::vector<size_t> tok_start;
    size_t tokens = 0, padded = 0, longest = 0, max_padded = 0;
};

corpus_layout layout_corpus(corpus& input, const std::vector<int32_t>& lens) {
    corpus_layout l;
    const size_t N = lens.size();
    input.docs = N;
    input.first_token.resize(N);
    input.length.resize(N);
    l.tok_start.resize(N);
    for (size_t d = 0; d < N; ++d) {
        input.first_token[d] = l.padded;
        input.length[d] = size_t(lens[d]);
        l.tok_start[d] = l.tokens;
        l.tokens += input.length[d];
        l.padded += (input.length[d] + 15) / 16 * 16;
        l.longest = std::max(l.longest, input.length[d]);
    }
    l.max_padded = (l.longest + 15) / 16 * 16 + 16;
    input.signs_low.assign(l.padded + 16, 0);
    input.signs_high.assign(l.padded + 16, 0);
    input.inverse_gamma.assign(l.padded + 16, 0.f);
    return l;
}

// Puts one token's code (D / 8 bytes: 8 or 16) and factor into padded slot dst; a 64-bit code
// leaves signs_high 0. The kernels take ginv = 1 / <sign / sqrt(D), x>, which is the 1-bit factor
// times sqrt(D) / 2.
inline void put_token(corpus& input, size_t dst, const uint8_t* code, float factor) {
    const float half_root = std::sqrt(float(input.dim)) / 2;
    std::memcpy(&input.signs_low[dst], code, 8);
    if (input.dim == 128)
        std::memcpy(&input.signs_high[dst], code + 8, 8);
    input.inverse_gamma[dst] = factor * half_root;  // 0 for an all-zero token
}

// Mean-embedding candidates per document: 31 for the chain order, or k when the graph keeps more,
// since the first k candidates start each document's list.
inline size_t cand_width_for(size_t k) {
    return std::max<size_t>(31, k);
}

// The start and the NN-descent iterations (see build_knn_graph). after_init runs once the start is
// done and `means` is released, before anything is scored. It fills `c` and `scorers`, which the
// start does not need, so the corpus and the means are never in memory together.
struct descent_result {
    std::vector<uint32_t> nbrs, cand;
};

descent_result descend(const corpus& input,
                       std::vector<float>& means,
                       size_t mean_dim,
                       const knn_graph_options& options,
                       std::vector<std::unique_ptr<pair_scorer>>& scorers,
                       knn_log& log,
                       const std::function<void()>& after_init) {
    const size_t N = means.size() / mean_dim, k = options.k;
    // ---- Start: the nearest documents by mean embedding ----
    auto t = clock_type::now();
    const size_t cand_width = cand_width_for(k), M = std::max<size_t>(32, cand_width + 1);
    descent_result result;
    auto& cand = result.cand;
    cand.resize(N * cand_width);
    std::string init_backend;
    {
        mean_nndescent_options mo;
        mo.k = M;
        mo.sample = 32;
        mo.seed = options.seed;
        const auto st = mean_nndescent(means.data(), N, mean_dim, cand_width, cand.data(), mo);
        init_backend = "nndescent (" + std::to_string(st.iterations) + " iterations" +
                       (st.int16 ? ", int16 VNNI" : "") + ")";
    }
    std::vector<float>().swap(means);
    fmt::format_to(std::back_inserter(log.head),
                   R"("init_backend": "{backend}", )",
                   "backend"_a = init_backend);
    log.stage("init_knn", since(t));
    after_init();
    auto score = [&](int tid, size_t x, size_t y) {
        return scorers[size_t(tid)]->score(x, y);
    };
    auto anchor = [&](int tid, size_t x) {
        scorers[size_t(tid)]->anchor(x);
    };
    t = clock_type::now();
    auto& nbrs = result.nbrs;
    nbrs.resize(N * k);
    std::vector<uint32_t> next(N * k), older;
    std::vector<float> sims(N * k), next_sims(N * k);
#pragma omp parallel
    {
        const int tid = omp_get_thread_num();
        std::vector<std::pair<float, uint32_t>> v(k);
#pragma omp for schedule(dynamic, 256)
        for (size_t u = 0; u < N; ++u) {
            anchor(tid, u);
            for (size_t j = 0; j < k; ++j)
                v[j] = {score(tid, u, cand[u * cand_width + j]), cand[u * cand_width + j]};
            std::sort(v.begin(), v.end(), better);
            for (size_t j = 0; j < k; ++j) {
                sims[u * k + j] = v[j].first;
                nbrs[u * k + j] = v[j].second;
            }
        }
    }
    auto mean_sim = [&] {
        double score = 0;
        for (float x : sims)
            score += x;
        return score / double(sims.size());
    };
    const double init_score_s = since(t);
    log.stage("init_score", init_score_s);
    log.iterations.push_back(
        fmt::format(R"({{"iter": 0, "seconds": {seconds:.3f}, "pairs": {pairs}, "changed": 1, )"
                    R"("mean_sim": {mean_sim:.6f}}})",
                    "seconds"_a = init_score_s,
                    "pairs"_a = N * k,
                    "mean_sim"_a = mean_sim()));
    // ---- NN-descent iterations ----
    std::vector<uint8_t> new_link(N * k, 1), new_hop(N * options.hops, 1);
    std::vector<uint32_t> rev_off(N + 1), rev_ids(N * k);
    for (size_t it = 1; it <= options.iters; ++it) {
        const auto ti = clock_type::now();
        if (it > 1) {  // flag what entered since the previous graph (older)
#pragma omp parallel for schedule(static, 4096)
            for (size_t u = 0; u < N; ++u) {
                const uint32_t* was = &older[u * k];
                for (size_t j = 0; j < k; ++j)
                    new_link[u * k + j] = std::find(was, was + k, nbrs[u * k + j]) == was + k;
                for (size_t h = 0; h < options.hops; ++h)
                    new_hop[u * options.hops + h] =
                        std::find(was, was + options.hops, nbrs[u * k + h]) == was + options.hops;
            }
        }
        // Reverse links v <- u grouped by v: only the links that entered.
        std::fill(rev_off.begin(), rev_off.end(), 0);
        for (size_t e = 0; e < N * k; ++e)
            if (new_link[e])
                ++rev_off[nbrs[e] + 1];
        for (size_t v = 0; v < N; ++v)
            rev_off[v + 1] += rev_off[v];
        {
            std::vector<uint32_t> fill(rev_off.begin(), rev_off.end() - 1);
            for (size_t u = 0; u < N; ++u)
                for (size_t j = 0; j < k; ++j)
                    if (new_link[u * k + j])
                        rev_ids[fill[nbrs[u * k + j]]++] = uint32_t(u);
        }
        std::atomic<uint64_t> pairs{0}, changed{0};
#pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            std::vector<uint32_t> cands, pool;
            std::vector<std::pair<float, uint32_t>> merged;
            uint64_t my_pairs = 0, my_changed = 0;
#pragma omp for schedule(dynamic, 256)
            for (size_t u = 0; u < N; ++u) {
                const uint32_t* cur = &nbrs[u * k];
                cands.clear();
                for (size_t j = 0; j < k; ++j) {
                    const size_t v = cur[j];
                    const bool link = new_link[u * k + j];
                    for (size_t h = 0; h < options.hops; ++h)
                        if (link || new_hop[v * options.hops + h])
                            cands.push_back(nbrs[v * k + h]);
                }
                const size_t r0 = rev_off[u], r1 = rev_off[u + 1];
                if (r1 - r0 <= options.rev) {
                    for (size_t q = r0; q < r1; ++q)
                        cands.push_back(rev_ids[q]);
                } else {  // a seeded random choice of `rev` of them
                    pool.assign(rev_ids.begin() + long(r0), rev_ids.begin() + long(r1));
                    std::mt19937_64 rng(options.seed * 1000003 + it * 7919 + u);
                    for (size_t q = 0; q < options.rev; ++q) {
                        std::swap(pool[q], pool[q + rng() % (pool.size() - q)]);
                        cands.push_back(pool[q]);
                    }
                }
                std::sort(cands.begin(), cands.end());
                cands.erase(std::unique(cands.begin(), cands.end()), cands.end());
                merged.clear();
                for (size_t j = 0; j < k; ++j)
                    merged.push_back({sims[u * k + j], cur[j]});
                bool anchored = false;
                for (uint32_t v : cands) {
                    if (v == u || std::find(cur, cur + k, v) != cur + k)
                        continue;
                    if (!anchored) {
                        anchor(tid, u);
                        anchored = true;
                    }
                    merged.push_back({score(tid, u, v), v});
                    ++my_pairs;
                }
                std::partial_sort(merged.begin(), merged.begin() + long(k), merged.end(), better);
                for (size_t j = 0; j < k; ++j) {
                    next[u * k + j] = merged[j].second;
                    next_sims[u * k + j] = merged[j].first;
                    my_changed += std::find(cur, cur + k, merged[j].second) == cur + k;
                }
            }
            pairs += my_pairs;
            changed += my_changed;
        }
        older.swap(nbrs);  // older = the graph this iteration started from
        nbrs.swap(next);   // nbrs = the new graph
        sims.swap(next_sims);
        next.resize(N * k);
        const double secs = since(ti), frac = double(changed) / double(N * k);
        const auto [rss, hwm] = memory_gib();
        log.iterations.push_back(
            fmt::format(R"({{"iter": {iter}, "seconds": {seconds:.3f}, "pairs": {pairs}, )"
                        R"("changed": {changed:.6f}, "mean_sim": {mean_sim:.6f}, )"
                        R"("rss_gib": {rss:.2f}, "peak_gib": {peak:.2f}}})",
                        "iter"_a = it,
                        "seconds"_a = secs,
                        "pairs"_a = pairs.load(),
                        "changed"_a = frac,
                        "mean_sim"_a = mean_sim(),
                        "rss"_a = rss,
                        "peak"_a = hwm));
        log_progress(
            "iter {iter:2} {seconds:7.1f} s  {pairs:.3g} pairs ({rate:.2f} M/s)  "
            "{changed:.4f} changed  rss {rss:.2f} GiB",
            "iter"_a = it,
            "seconds"_a = secs,
            "pairs"_a = double(pairs),
            "rate"_a = double(pairs) / secs / 1e6,
            "changed"_a = frac,
            "rss"_a = rss);
        if (frac < options.stop)
            break;
    }
    return result;
}

void check_options(const knn_graph_options& options) {
    if (options.k == 0 || options.k > 128 || options.hops > options.k)
        throw std::invalid_argument("k must be 1..128 and hops <= k");
}

void write_head(knn_log& log,
                size_t N,
                size_t tokens,
                const knn_graph_options& options,
                knn_detail::chamfer_kernel kernel) {
    fmt::format_to(std::back_inserter(log.head),
                   R"("docs": {docs}, "tokens": {tokens}, "threads": {threads}, "k": {k}, )"
                   R"("hops": {hops}, "rev": {rev}, "stop": {stop:g}, "kernel": "{kernel}", )",
                   "docs"_a = N,
                   "tokens"_a = tokens,
                   "threads"_a = omp_get_max_threads(),
                   "k"_a = options.k,
                   "hops"_a = options.hops,
                   "rev"_a = options.rev,
                   "stop"_a = options.stop,
                   "kernel"_a = knn_detail::kernel_name(kernel));
}

std::vector<std::unique_ptr<pair_scorer>> thread_scorers(const corpus& input,
                                                         knn_detail::chamfer_kernel kernel,
                                                         size_t max_padded) {
    std::vector<std::unique_ptr<pair_scorer>> score;
    for (int t = 0; t < omp_get_max_threads(); ++t)
        score.push_back(knn_detail::make_scorer(input, kernel, max_padded));
    return score;
}
}  // namespace

knn_graph_result build_knn_graph(const std::vector<int>& doc_lens,
                                 size_t dim,
                                 size_t code_bits,
                                 const uint8_t* codes,
                                 const float* factors,
                                 std::vector<float> means,
                                 const knn_graph_options& options) {
    check_options(options);
    const auto kernel = knn_detail::best_kernel();
    const auto t_build = clock_type::now();
    knn_log log;
    auto t = clock_type::now();
    const std::vector<int32_t> lens(doc_lens.begin(), doc_lens.end());
    const size_t N = lens.size();
    if (code_bits != 64 && code_bits != 128)
        throw std::invalid_argument("kNN graph: codes must have 64 or 128 bits (dimension <= 128)");
    if (!dim || dim > code_bits || means.size() != N * dim)
        throw std::invalid_argument("kNN graph: means must be documents x dimension");
    size_t tokens = 0;
    for (int32_t len : lens)
        tokens += size_t(len);
    write_head(log, N, tokens, options, kernel);
    // The corpus (the codes again, padded per document) is built after the start frees the means.
    corpus input;
    std::vector<std::unique_ptr<pair_scorer>> scorers;
    auto load = [&] {
        t = clock_type::now();
        input.dim = code_bits;
        const auto l = layout_corpus(input, lens);
#pragma omp parallel for schedule(dynamic, 1024)
        for (size_t d = 0; d < N; ++d)
            for (size_t i = 0; i < input.length[d]; ++i) {
                const size_t src = l.tok_start[d] + i;
                put_token(
                    input, input.first_token[d] + i, codes + src * (code_bits / 8), factors[src]);
            }
        if (kernel == knn_detail::chamfer_kernel::kLut)
            knn_detail::transpose_codes(input);
        scorers = thread_scorers(input, kernel, l.max_padded);
        log.stage("load", since(t));
    };
    auto result = descend(input, means, dim, options, scorers, log, load);
    log.stage("build_total", since(t_build));
    knn_graph_result out;
    out.graph = std::move(result.nbrs);
    out.cand = std::move(result.cand);
    out.docs = N;
    out.k = options.k;
    out.cand_width = cand_width_for(options.k);
    out.log = log.json();
    return out;
}

}  // namespace mars::construction
