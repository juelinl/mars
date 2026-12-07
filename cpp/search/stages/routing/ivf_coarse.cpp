// The routers' coarse layer (ivf_coarse.hpp): back-end choice and the per-query selection of each
// token's nearest coarse clusters.
#include "search/stages/routing/ivf_coarse.hpp"
#include <immintrin.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include "search/stages/routing/coarse_select.hpp"

namespace mars::search {
namespace {
using clock_type = std::chrono::steady_clock;

double since(clock_type::time_point t) {
    return std::chrono::duration<double, std::milli>(clock_type::now() - t).count();
}

// A team's coarse scores (tokens x clusters) and bf16 query rows, kept across queries.
struct coarse_scores_scratch {
    std::vector<float> scores;
    std::vector<uint16_t> bf16_rows;
};

// A worker's coarse selection of one token.
struct coarse_worker_scratch {
    coarse_select_scratch select;
    std::vector<coarse_cluster> nearest;
};
}  // namespace

// The RaBitQ library's AVX-512 float kernel with its accumulator layout, so the distances, and
// therefore the RaBitQ router's routes, are bit-identical to the library's.
float squared_l2(const float* a, const float* b, size_t n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    auto step = [&](__m512 sum, size_t at) {
        const __m512 d = _mm512_sub_ps(_mm512_loadu_ps(a + at), _mm512_loadu_ps(b + at));
        return _mm512_fmadd_ps(d, d, sum);
    };
    size_t i = 0;
    for (; n - i >= 64; i += 64) {
        s0 = step(s0, i);
        s1 = step(s1, i + 16);
        s2 = step(s2, i + 32);
        s3 = step(s3, i + 48);
    }
    __m512 sum = _mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3));
    for (; n - i >= 16; i += 16)
        sum = step(sum, i);
    if (i < n) {
        const __mmask16 m = __mmask16((1u << (n - i)) - 1);
        const __m512 d =
            _mm512_sub_ps(_mm512_maskz_loadu_ps(m, a + i), _mm512_maskz_loadu_ps(m, b + i));
        sum = _mm512_fmadd_ps(d, d, sum);
    }
    return _mm512_reduce_add_ps(sum);
}

ivf_coarse::ivf_coarse(std::vector<float> centroids, size_t clusters, size_t dim)
    : clusters_(clusters), dim_(dim), centroids_(std::move(centroids)) {
    if (!clusters || !dim || centroids_.size() != clusters * dim)
        throw std::invalid_argument("coarse centroids shape");
    gemm_.pack(dim_, clusters_, [&](size_t c) { return centroids_.data() + c * dim_; });
}

ivf_coarse::backend ivf_coarse::named(const std::string& name) {
    using kernels::nearest::available;
    using nb = kernels::nearest::backend;
    if (name == "auto")
        return available(nb::kAmx)          ? backend::kAmxBf16
               : available(nb::kAvx512Bf16) ? backend::kAvx512Bf16
                                            : backend::kFp32;
    const auto kind =
        name == "fp32"          ? backend::kFp32
        : name == "avx512-bf16" ? backend::kAvx512Bf16
        : name == "amx-bf16"
            ? backend::kAmxBf16
            : throw std::invalid_argument(
                  "router coarse must be auto, amx-bf16, avx512-bf16 or fp32: " + name);
    if (kind == backend::kAmxBf16 && !available(nb::kAmx))
        throw std::invalid_argument(
            "router coarse amx-bf16: AMX-BF16 is not available on this CPU");
    if (kind == backend::kAvx512Bf16 && !available(nb::kAvx512Bf16))
        throw std::invalid_argument(
            "router coarse avx512-bf16: AVX512-BF16 is not available on this CPU");
    return kind;
}

const char* ivf_coarse::name(backend b) {
    return b == backend::kAmxBf16 ? "amx-bf16" : b == backend::kAvx512Bf16 ? "avx512-bf16" : "fp32";
}

void ivf_coarse::set_backend(backend kind) {
    kind_ = kind;
    if (kind == backend::kFp32)
        return;
    if (dim_ % 32 || dim_ > 512)
        throw std::invalid_argument("bf16 router coarse: dimension % 32 == 0, <= 512");
    kernels::nearest::pack(centroids_.data(),
                           clusters_,
                           dim_,
                           kind == backend::kAmxBf16 ? kernels::nearest::backend::kAmx
                                                     : kernels::nearest::backend::kAvx512Bf16,
                           bf16_);
}

void ivf_coarse::select(const exec::team& team,
                        const float* rotated,
                        size_t num_queries,
                        size_t probes,
                        distance kind,
                        std::vector<pick>& out,
                        router_profile& profile) const {
    if (!probes || probes > clusters_)
        throw std::invalid_argument("coarse probes must be 1..clusters");
    const auto start = clock_type::now();
    const size_t dim = dim_;
    auto& scratch = team.shared<coarse_scores_scratch>();
    auto& scores = scratch.scores;
    scores.resize(num_queries * clusters_);
    out.resize(num_queries * probes);
    if (kind_ == backend::kFp32) {
        gemm_.search_scores(team, rotated, num_queries, scores.data());
        profile.coarse_gemm_ms = since(start);
        team.for_blocks(num_queries, [&](size_t q, size_t worker) {
            auto& selected = team.local<coarse_worker_scratch>(worker);
            selected.nearest.resize(probes);
            coarse_select(scores.data() + q * clusters_,
                          clusters_,
                          probes,
                          selected.select,
                          selected.nearest.data());
            const auto& all = selected.nearest;
            const float* row = rotated + q * dim;
            if (kind == distance::kL2) {  // the exact centroid distance
                for (size_t r = 0; r < probes; ++r)
                    out[q * probes + r] = {all[r].id,
                                           std::sqrt(squared_l2(row, centroid(all[r].id), dim))};
                return;
            }
            float norm = 0;  // ||q - c||^2 from the GEMM score
            for (size_t d = 0; d < dim; ++d)
                norm += row[d] * row[d];
            for (size_t r = 0; r < probes; ++r)
                out[q * probes + r] = {all[r].id, std::max(0.0f, norm + all[r].score)};
        });
        return;
    }
    // bf16 GEMM over chunks of centroids, then per token a 2 x probes shortlist reranked by exact
    // FP32 distance.
    auto& qbf = scratch.bf16_rows;
    qbf.resize(num_queries * dim);
    kernels::nearest::to_bf16(rotated, qbf.data(), num_queries * dim);
    constexpr size_t chunk = 512;
    const size_t chunks = (bf16_.padded + chunk - 1) / chunk;
    team.for_blocks(chunks, [&](size_t i, size_t) {
        const size_t begin = i * chunk, end = std::min(bf16_.padded, begin + chunk);
        kernels::nearest::scores(
            bf16_, qbf.data(), num_queries, begin, end, scores.data(), clusters_);
    });
    profile.coarse_gemm_ms = since(start);
    const size_t shortlist = std::min(clusters_, 2 * probes);
    team.for_blocks(num_queries, [&](size_t q, size_t worker) {
        auto& selected = team.local<coarse_worker_scratch>(worker);
        selected.nearest.resize(shortlist);
        coarse_select(scores.data() + q * clusters_,
                      clusters_,
                      shortlist,
                      selected.select,
                      selected.nearest.data());
        auto& all = selected.nearest;
        for (auto& b : all)
            b.score = squared_l2(rotated + q * dim, centroid(b.id), dim);
        std::partial_sort(all.begin(),
                          all.begin() + probes,
                          all.end(),
                          [](const coarse_cluster& a, const coarse_cluster& b) {
                              return a.score != b.score ? a.score < b.score : a.id < b.id;
                          });
        for (size_t r = 0; r < probes; ++r)
            out[q * probes + r] = {
                all[r].id, kind == distance::kSquared ? all[r].score : std::sqrt(all[r].score)};
    });
}
}  // namespace mars::search
