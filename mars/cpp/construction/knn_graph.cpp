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
#include "core/print.hpp"
#include "kernels/chamfer/corpus.hpp"
#include "kernels/gemm/nearest.hpp"

using namespace fmt::literals;

namespace mars::construction {
namespace knn_detail {
namespace {
using namespace mars::kernels::chamfer;

// The scalar popcount scorer. It gives the scores of chamfer_one_bit_avx512 and its _nofactor
// variant bit for bit: the same integer D - 2 hamming, float products and maxima in the same order.
class portable_scorer final : public pair_scorer {
public:
    portable_scorer(const corpus& c, bool constant_factor, size_t max_padded)
        : c_(c), constant_(constant_factor), xbuf_(max_padded), ybuf_(max_padded) {}

    void anchor(size_t) override {}

    float score(size_t x, size_t y) override { return constant_ ? nofactor(x, y) : exact(x, y); }

    float exact(size_t x, size_t y) override {
        const size_t lx = c_.len[x], ly = c_.len[y], sx = c_.start[x], sy = c_.start[y];
        float* xmax = xbuf_.data();
        float* ymax = ybuf_.data();
        const float neg = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < ly; ++j)
            ymax[j] = neg;
        for (size_t i = 0; i < lx; ++i) {
            const size_t a = sx + i;
            const uint64_t alo = c_.lo[a], ahi = c_.hi[a];
            const float ga = c_.ginv[a];
            float best = neg;
            for (size_t j = 0; j < ly; ++j) {
                const int h = __builtin_popcountll(alo ^ c_.lo[sy + j]) +
                              __builtin_popcountll(ahi ^ c_.hi[sy + j]);
                const float s = float(int(D) - 2 * h) * (ga * (c_.ginv[sy + j] / float(D)));
                best = best > s ? best : s;
                ymax[j] = ymax[j] > s ? ymax[j] : s;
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
    float nofactor(size_t x, size_t y) {
        const size_t lx = c_.len[x], ly = c_.len[y], sx = c_.start[x], sy = c_.start[y];
        auto* xi = reinterpret_cast<int32_t*>(xbuf_.data());
        auto* yi = reinterpret_cast<int32_t*>(ybuf_.data());
        const int32_t low = std::numeric_limits<int32_t>::min();
        for (size_t j = 0; j < ly; ++j)
            yi[j] = low;
        for (size_t i = 0; i < lx; ++i) {
            const size_t a = sx + i;
            int32_t best = low;
            for (size_t j = 0; j < ly; ++j) {
                const int32_t t = int32_t(D) - 2 * (__builtin_popcountll(c_.lo[a] ^ c_.lo[sy + j]) +
                                                    __builtin_popcountll(c_.hi[a] ^ c_.hi[sy + j]));
                best = std::max(best, t);
                yi[j] = std::max(yi[j], t);
            }
            xi[i] = best;
        }
        int64_t a = 0, b = 0;
        for (size_t i = 0; i < lx; ++i)
            a += xi[i];
        for (size_t j = 0; j < ly; ++j)
            b += yi[j];
        return 0.5f * (float(a) / float(lx) + float(b) / float(ly)) / float(D);
    }

    const corpus& c_;
    bool constant_;
    std::vector<float> xbuf_, ybuf_;
};
}  // namespace

const char* kernel_name(chamfer_kernel k) {
    return k == chamfer_kernel::amx      ? "amx-int8"
           : k == chamfer_kernel::avx512 ? "avx512-popcount"
           : k == chamfer_kernel::lut    ? "avx512-lut"
                                         : "portable";
}

chamfer_kernel best_kernel() {
    for (auto k : {chamfer_kernel::amx, chamfer_kernel::avx512, chamfer_kernel::lut})
        if (kernel_available(k))
            return k;
    return chamfer_kernel::portable;
}

chamfer_kernel kernel_named(const std::string& name) {
    if (name == "auto")
        return best_kernel();
    for (auto k : {chamfer_kernel::amx,
                   chamfer_kernel::avx512,
                   chamfer_kernel::lut,
                   chamfer_kernel::portable})
        if (name == (k == chamfer_kernel::amx      ? "amx"
                     : k == chamfer_kernel::avx512 ? "avx512"
                     : k == chamfer_kernel::lut    ? "lut"
                                                   : "portable")) {
            if (!kernel_available(k))
                throw std::runtime_error(k == chamfer_kernel::amx ? "AMX-INT8 unavailable"
                                         : k == chamfer_kernel::avx512
                                             ? "AVX-512 VPOPCNTDQ unavailable"
                                             : "AVX-512BW unavailable");
            return k;
        }
    throw std::invalid_argument("kNN kernel must be auto, amx, avx512, lut or portable: " + name);
}

void transpose_codes(corpus& c) {
    size_t padded = 0;
    for (size_t d = 0; d < c.docs; ++d)
        padded = std::max(padded, c.start[d] + (c.len[d] + 15) / 16 * 16);
    c.tb.assign(padded * 16 + 64, 0);
#pragma omp parallel for schedule(dynamic, 1024)
    for (size_t d = 0; d < c.docs; ++d) {
        const size_t lp = (c.len[d] + 15) / 16 * 16;
        uint8_t* out = c.tb.data() + c.start[d] * 16;
        for (size_t t = 0; t < c.len[d]; ++t) {
            const uint64_t w[2] = {c.lo[c.start[d] + t], c.hi[c.start[d] + t]};
            for (size_t j = 0; j < 16; ++j)
                out[j * lp + t] = uint8_t(w[j / 8] >> (8 * (j % 8)));
        }
    }
}

std::unique_ptr<pair_scorer> make_scorer(const corpus& c,
                                         chamfer_kernel kernel,
                                         bool constant_factor,
                                         size_t max_padded) {
    if (kernel == chamfer_kernel::portable)
        return std::make_unique<portable_scorer>(c, constant_factor, max_padded);
    if (kernel == chamfer_kernel::lut)
        return make_lut_scorer(c, constant_factor, max_padded);
    return make_simd_scorer(c, kernel == chamfer_kernel::amx, constant_factor, max_padded);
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
    std::ifstream f("/proc/self/status");
    double rss = 0, hwm = 0;
    for (std::string line; std::getline(f, line);) {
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
        print_stderr("{stage:<12} {seconds:8.1f} s  rss {rss:6.2f} GiB  peak {peak:6.2f} GiB",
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

corpus_layout layout_corpus(corpus& c, const std::vector<int32_t>& lens) {
    corpus_layout l;
    const size_t N = lens.size();
    c.docs = N;
    c.start.resize(N);
    c.len.resize(N);
    l.tok_start.resize(N);
    for (size_t d = 0; d < N; ++d) {
        c.start[d] = l.padded;
        c.len[d] = size_t(lens[d]);
        l.tok_start[d] = l.tokens;
        l.tokens += c.len[d];
        l.padded += (c.len[d] + 15) / 16 * 16;
        l.longest = std::max(l.longest, c.len[d]);
    }
    l.max_padded = (l.longest + 15) / 16 * 16 + 16;
    c.lo.assign(l.padded + 16, 0);
    c.hi.assign(l.padded + 16, 0);
    c.ginv.assign(l.padded + 16, 0.f);
    return l;
}

// Puts one token's code (16 bytes) and factor into padded slot dst. The kernels take
// ginv = 1 / <sign / sqrt(D), x>, which is the 1-bit factor times sqrt(D) / 2.
inline void put_token(corpus& c, size_t dst, const uint8_t* code, float factor) {
    const float half_root = std::sqrt(float(D)) / 2;
    std::memcpy(&c.lo[dst], code, 8);
    std::memcpy(&c.hi[dst], code + 8, 8);
    c.ginv[dst] = factor * half_root;  // 0 for an all-zero token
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

descent_result descend(const corpus& c,
                       std::vector<float>& means,
                       const knn_graph_options& o,
                       std::vector<std::unique_ptr<pair_scorer>>& scorers,
                       knn_log& log,
                       const std::function<void()>& after_init) {
    const size_t N = means.size() / D, k = o.k;
    // ---- Start: the nearest documents by mean embedding ----
    auto t = clock_type::now();
    const size_t cand_width = cand_width_for(k), M = std::max<size_t>(32, cand_width + 1);
    descent_result r;
    auto& cand = r.cand;
    cand.resize(N * cand_width);
    std::string init_backend;
    if (o.nndescent_start) {
        mean_nndescent_options mo;
        mo.k = M;
        mo.sample = 32;
        mo.seed = o.seed;
        mo.int16 = o.mean_int16;
        const auto st = mean_nndescent(means.data(), N, D, cand_width, cand.data(), mo);
        init_backend = "nndescent (" + std::to_string(st.iterations) + " iterations" +
                       (st.int16 ? ", int16 VNNI" : "") + ")";
    } else {
        namespace nn = mars::kernels::nearest;
        const auto backend = nn::best_available();  // AMX-BF16 where available
        init_backend = nn::name(backend);
        nn::packed_centroids packed;
        nn::pack(means.data(), N, D, backend, packed);
        std::vector<uint16_t> qbf(nn::uses_bf16(backend) ? N * D : 0);
        if (nn::uses_bf16(backend))
            nn::to_bf16(means.data(), qbf.data(), N * D);
        const void* queries =
            nn::uses_bf16(backend) ? static_cast<const void*>(qbf.data()) : means.data();
        const size_t qstride = nn::uses_bf16(backend) ? D * 2 : D * 4;  // bytes per query row
        const size_t qblock = 256;
#pragma omp parallel
        {
            std::vector<float> sc(qblock * M);
            std::vector<uint32_t> id(qblock * M);
#pragma omp for schedule(dynamic, 1)
            for (size_t b0 = 0; b0 < N; b0 += qblock) {
                const size_t nq = std::min(qblock, N - b0);
                nn::top_m(packed,
                          static_cast<const uint8_t*>(queries) + b0 * qstride,
                          nq,
                          M,
                          sc.data(),
                          id.data());
                for (size_t q = 0; q < nq; ++q) {
                    size_t w = 0;
                    for (size_t j = 0; j < M && w < cand_width; ++j) {
                        const uint32_t v = id[q * M + j];
                        if (v != uint32_t(b0 + q) && v < N)
                            cand[(b0 + q) * cand_width + w++] = v;
                    }
                    for (; w < cand_width; ++w)
                        cand[(b0 + q) * cand_width + w] = cand[(b0 + q) * cand_width + w - 1];
                }
            }
        }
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
    auto& nbrs = r.nbrs;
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
        double s = 0;
        for (float x : sims)
            s += x;
        return s / double(sims.size());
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
    std::vector<uint8_t> new_link(N * k, 1), new_hop(N * o.hops, 1);
    std::vector<uint32_t> rev_off(N + 1), rev_ids(N * k);
    for (size_t it = 1; it <= o.iters; ++it) {
        const auto ti = clock_type::now();
        if (o.incremental && it > 1) {  // flag what entered since the previous graph (older)
#pragma omp parallel for schedule(static, 4096)
            for (size_t u = 0; u < N; ++u) {
                const uint32_t* was = &older[u * k];
                for (size_t j = 0; j < k; ++j)
                    new_link[u * k + j] = std::find(was, was + k, nbrs[u * k + j]) == was + k;
                for (size_t h = 0; h < o.hops; ++h)
                    new_hop[u * o.hops + h] =
                        std::find(was, was + o.hops, nbrs[u * k + h]) == was + o.hops;
            }
        }
        // Reverse links v <- u grouped by v; in incremental mode only the links that entered.
        std::fill(rev_off.begin(), rev_off.end(), 0);
        for (size_t e = 0; e < N * k; ++e)
            if (!o.incremental || new_link[e])
                ++rev_off[nbrs[e] + 1];
        for (size_t v = 0; v < N; ++v)
            rev_off[v + 1] += rev_off[v];
        {
            std::vector<uint32_t> fill(rev_off.begin(), rev_off.end() - 1);
            for (size_t u = 0; u < N; ++u)
                for (size_t j = 0; j < k; ++j)
                    if (!o.incremental || new_link[u * k + j])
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
                    const bool link = !o.incremental || new_link[u * k + j];
                    for (size_t h = 0; h < o.hops; ++h)
                        if (link || new_hop[v * o.hops + h])
                            cands.push_back(nbrs[v * k + h]);
                }
                const size_t r0 = rev_off[u], r1 = rev_off[u + 1];
                if (r1 - r0 <= o.rev) {
                    for (size_t q = r0; q < r1; ++q)
                        cands.push_back(rev_ids[q]);
                } else {  // a seeded random choice of `rev` of them
                    pool.assign(rev_ids.begin() + long(r0), rev_ids.begin() + long(r1));
                    std::mt19937_64 rng(o.seed * 1000003 + it * 7919 + u);
                    for (size_t q = 0; q < o.rev; ++q) {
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
        print_stderr(
            "iter {iter:2} {seconds:7.1f} s  {pairs:.3g} pairs ({rate:.2f} M/s)  "
            "{changed:.4f} changed  rss {rss:.2f} GiB",
            "iter"_a = it,
            "seconds"_a = secs,
            "pairs"_a = double(pairs),
            "rate"_a = double(pairs) / secs / 1e6,
            "changed"_a = frac,
            "rss"_a = rss);
        if (frac < o.stop)
            break;
    }
    return r;
}

void check_options(const knn_graph_options& o) {
    if (o.k == 0 || o.k > 128 || o.hops > o.k)
        throw std::invalid_argument("k must be 1..128 and hops <= k");
}

void write_head(knn_log& log,
                size_t N,
                size_t tokens,
                const knn_graph_options& o,
                knn_detail::chamfer_kernel kernel) {
    fmt::format_to(
        std::back_inserter(log.head),
        R"("docs": {docs}, "tokens": {tokens}, "threads": {threads}, "k": {k}, )"
        R"("hops": {hops}, "rev": {rev}, "stop": {stop:g}, "incremental": {incremental}, )"
        R"("kernel": "{kernel}", "factors": "{factors}", )",
        "docs"_a = N,
        "tokens"_a = tokens,
        "threads"_a = omp_get_max_threads(),
        "k"_a = o.k,
        "hops"_a = o.hops,
        "rev"_a = o.rev,
        "stop"_a = o.stop,
        "incremental"_a = o.incremental ? "true" : "false",
        "kernel"_a = knn_detail::kernel_name(kernel),
        "factors"_a = o.constant_factor ? "none" : "fp32");
}

std::vector<std::unique_ptr<pair_scorer>> thread_scorers(const corpus& c,
                                                         knn_detail::chamfer_kernel kernel,
                                                         bool constant_factor,
                                                         size_t max_padded) {
    std::vector<std::unique_ptr<pair_scorer>> s;
    for (int t = 0; t < omp_get_max_threads(); ++t)
        s.push_back(knn_detail::make_scorer(c, kernel, constant_factor, max_padded));
    return s;
}
}  // namespace

void save_npy_u32(const std::string& path, const uint32_t* v, size_t rows, size_t cols) {
    std::string head =
        fmt::format("{{'descr': '<u4', 'fortran_order': False, 'shape': ({rows}, {cols}), }}",
                    "rows"_a = rows,
                    "cols"_a = cols);
    while ((10 + head.size() + 1) % 64)
        head += ' ';
    head += '\n';
    std::ofstream o(path, std::ios::binary);
    o.write("\x93NUMPY\x01\x00", 8);
    const uint16_t n = uint16_t(head.size());
    o.write(reinterpret_cast<const char*>(&n), 2);
    o.write(head.data(), std::streamsize(head.size()));
    o.write(reinterpret_cast<const char*>(v), std::streamsize(rows * cols * 4));
    if (!o)
        throw std::runtime_error("cannot write " + path);
}

knn_graph_result build_knn_graph(const std::vector<int>& doc_lens,
                                 const uint8_t* codes,
                                 const float* factors,
                                 std::vector<float> means,
                                 const knn_graph_options& o) {
    check_options(o);
    const auto kernel = knn_detail::kernel_named(o.kernel);
    const auto t_build = clock_type::now();
    knn_log log;
    auto t = clock_type::now();
    const std::vector<int32_t> lens(doc_lens.begin(), doc_lens.end());
    const size_t N = lens.size();
    if (means.size() != N * D)
        throw std::invalid_argument("kNN graph: means must be documents x 128");
    size_t tokens = 0;
    for (int32_t len : lens)
        tokens += size_t(len);
    write_head(log, N, tokens, o, kernel);
    // The corpus (the codes again, padded per document) is built after the start frees the means.
    corpus c;
    std::vector<std::unique_ptr<pair_scorer>> scorers;
    auto load = [&] {
        t = clock_type::now();
        const auto l = layout_corpus(c, lens);
#pragma omp parallel for schedule(dynamic, 1024)
        for (size_t d = 0; d < N; ++d)
            for (size_t i = 0; i < c.len[d]; ++i) {
                const size_t src = l.tok_start[d] + i;
                put_token(c, c.start[d] + i, codes + src * 16, factors[src]);
            }
        if (kernel == knn_detail::chamfer_kernel::lut)
            knn_detail::transpose_codes(c);
        scorers = thread_scorers(c, kernel, o.constant_factor, l.max_padded);
        log.stage("load", since(t));
    };
    auto r = descend(c, means, o, scorers, log, load);
    log.stage("build_total", since(t_build));
    knn_graph_result out;
    out.graph = std::move(r.nbrs);
    out.cand = std::move(r.cand);
    out.docs = N;
    out.k = o.k;
    out.cand_width = cand_width_for(o.k);
    out.log = log.json();
    return out;
}

}  // namespace mars::construction
