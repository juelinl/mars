// Nearest-centroid search: packing, CPU checks and dispatch to the kernels (nearest_avx512.cpp,
// nearest_avx512bf16.cpp, nearest_amx.cpp).
#include "kernels/gemm/nearest.hpp"
#include <cpuid.h>
#include <immintrin.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include "kernels/gemm/nearest_top_avx512.hpp"

namespace mars::kernels::nearest {
// nearest_amx.cpp (compiled with AMX flags).
bool amx_granted();
void top_m_amx(const packed_centroids& c,
               const uint16_t* queries,
               size_t num_queries,
               detail::top_rows& top);
// nearest_avx512bf16.cpp (compiled with AVX512-BF16).
void top_m_avx512_bf16(const packed_centroids& c,
                       const uint16_t* queries,
                       size_t num_queries,
                       detail::top_rows& top);
void scores_amx(const packed_centroids& c,
                const uint16_t* queries,
                size_t num_queries,
                size_t begin,
                size_t end,
                float* out,
                size_t stride);
void scores_avx512_bf16(const packed_centroids& c,
                        const uint16_t* queries,
                        size_t num_queries,
                        size_t begin,
                        size_t end,
                        float* out,
                        size_t stride);
// nearest_avx512.cpp.
void top_m_fp32(const packed_centroids& c,
                const float* queries,
                size_t num_queries,
                detail::top_rows& top);

namespace {
// Top-1 by lane-wise minima up to this many padded centroids (see top_m).
constexpr size_t kLaneMaxCentroids = 8192;
}  // namespace

void pack(const float* centroids, size_t count, size_t dim, backend kind, packed_centroids& out) {
    if (dim == 0 || dim % 32 || dim > 512)
        throw std::invalid_argument("nearest: dim must be a multiple of 32, <= 512");
    out.kind = kind;
    out.count = count;
    out.dim = dim;
    out.padded = (count + 31) / 32 * 32;
    out.norms.assign(out.padded, std::numeric_limits<float>::infinity());
    for (size_t j = 0; j < count; ++j) {
        float s = 0;
        for (size_t k = 0; k < dim; ++k)
            s += centroids[j * dim + k] * centroids[j * dim + k];
        out.norms[j] = s;
    }
    out.fp32.clear();
    out.bf16.clear();
    auto value = [&](size_t j, size_t k) {
        return j < count ? centroids[j * dim + k] : 0.0f;
    };
    if (kind == backend::kFp32) {
        // [block of 16][dim][16]: dimension k of 16 consecutive centroids is one 64-byte vector,
        // one centroid per lane.
        out.fp32.assign(out.padded * dim, 0.0f);
        for (size_t j = 0; j < out.padded; ++j)
            for (size_t k = 0; k < dim; ++k)
                out.fp32[(j / 16 * dim + k) * 16 + j % 16] = value(j, k);
    } else {
        // Tile B for block b, step s: 16 rows (dimension pairs), each 16 centroids x 2 bf16 (VNNI
        // pair layout), 1 KiB contiguous. Centroid j's dimension k sits in block j / 16, step
        // k / 32, row (k % 32) / 2, column (j % 16) * 2 + k % 2: row p of step s holds dimensions
        // 32 s + 2p and 32 s + 2p + 1 of the block's 16 centroids, interleaved.
        out.bf16.assign(out.padded * dim, 0);
        for (size_t j = 0; j < out.padded; ++j)
            for (size_t k = 0; k < dim; ++k) {
                const size_t step = k / 32, pair = (k % 32) / 2, half = k % 2;
                const float v = value(j, k);
                uint16_t h;
                to_bf16(&v, &h, 1);
                out.bf16[(((j / 16) * (dim / 32) + step) * 16 + pair) * 32 + (j % 16) * 2 + half] =
                    h;
            }
    }
}

const char* name(backend b) {
    return b == backend::kAmx ? "amx-bf16" : b == backend::kAvx512Bf16 ? "avx512-bf16" : "fp32";
}

bool avx512_bf16_available() {
    // CPUID.(7,1):EAX bit 5 AVX512_BF16.
    static const bool ok = [] {
        unsigned a, b, c, d;
        if (!__get_cpuid_count(7, 1, &a, &b, &c, &d))
            return false;
        return bool(a >> 5 & 1) && __builtin_cpu_supports("avx512f");
    }();
    return ok;
}

bool available(backend b) {
    return b == backend::kAmx          ? amx_available()
           : b == backend::kAvx512Bf16 ? avx512_bf16_available()
                                       : true;
}

backend best_available() {
    return amx_available() ? backend::kAmx : backend::kFp32;
}

bool amx_available() {
    // CPUID.(7,0):EDX bit 22 AMX-BF16, bit 24 AMX-TILE.
    static const bool ok = [] {
        unsigned a, b, c, d;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d))
            return false;
        return (d >> 22 & 1) && (d >> 24 & 1) && amx_granted();
    }();
    return ok;
}

void to_bf16(const float* in, uint16_t* out, size_t n) {
    size_t i = 0;
#if defined(__AVX512F__)
    // Round to nearest even: u + 0x7FFF + ((u >> 16) & 1), keep the high half. 16 floats per
    // step, the scalar loop below in each 32-bit lane: reinterpret the float bits as an integer u
    // (castps_si512 moves no data), round, shift the high half down, then cvtepi32_epi16 keeps
    // the low 16 bits of each lane, packing the 16 results into 32 bytes for one store.
    const __m512i bias = _mm512_set1_epi32(0x7FFF), one = _mm512_set1_epi32(1);
    for (; i + 16 <= n; i += 16) {
        const __m512i u = _mm512_castps_si512(_mm512_loadu_ps(in + i));
        const __m512i r = _mm512_add_epi32(_mm512_add_epi32(u, bias),
                                           _mm512_and_si512(_mm512_srli_epi32(u, 16), one));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i),
                            _mm512_cvtepi32_epi16(_mm512_srli_epi32(r, 16)));
    }
#endif
    for (; i < n; ++i) {
        uint32_t u;
        std::memcpy(&u, in + i, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        out[i] = uint16_t(u >> 16);
    }
}

void top_m(const packed_centroids& c,
           const void* queries,
           size_t num_queries,
           size_t m,
           float* scores,
           uint32_t* ids) {
    // m > 8 keeps each row's list sorted in scores and ids by insertion (top_rows::insert): any m
    // works, at O(m) per accepted offer; 256 bounds that cost.
    if (m == 0 || m > 256)
        throw std::invalid_argument("nearest: m must be in 1..256");
    std::vector<float> threshold(num_queries);
    // Top-1 over few centroids improves the best on most blocks: lane-wise
    // minima win. Over many, improvements are rare and the threshold
    // compare-and-skip path is cheaper. c.lane_top1 forces one.
    const bool lanes =
        m == 1 && (c.lane_top1 >= 0 ? c.lane_top1 == 1 : c.padded <= kLaneMaxCentroids);
    const bool list = !lanes && m <= 8;
    aligned_vector_64<float> lane_score(lanes ? num_queries * 16 : 0),
        list_score(list ? num_queries * 8 : 0);
    aligned_vector_64<uint32_t> lane_id(lanes ? num_queries * 16 : 0),
        list_id(list ? num_queries * 8 : 0);
    detail::top_rows top{m, scores, ids, threshold.data()};
    if (lanes)
        top.lane_score = lane_score.data(), top.lane_id = lane_id.data();
    if (list)
        top.list_score = list_score.data(), top.list_id = list_id.data();
    top.reset(num_queries);
    if (!available(c.kind))
        throw std::runtime_error(std::string("nearest: ") + name(c.kind) + " is unavailable");
    if (c.kind == backend::kFp32)
        top_m_fp32(c, static_cast<const float*>(queries), num_queries, top);
    else if (c.kind == backend::kAvx512Bf16)
        top_m_avx512_bf16(c, static_cast<const uint16_t*>(queries), num_queries, top);
    else
        top_m_amx(c, static_cast<const uint16_t*>(queries), num_queries, top);
    top.finish(num_queries);
}

void scores(const packed_centroids& c,
            const uint16_t* queries,
            size_t num_queries,
            size_t begin,
            size_t end,
            float* out,
            size_t stride) {
    if (!uses_bf16(c.kind) || num_queries > 32 || begin % 32 || end % 32 || end > c.padded)
        throw std::invalid_argument(
            "nearest::scores: bf16 back end, <= 32 queries, 32-aligned range");
    if (!available(c.kind))
        throw std::runtime_error(std::string("nearest: ") + name(c.kind) + " is unavailable");
    if (c.kind == backend::kAmx)
        scores_amx(c, queries, num_queries, begin, end, out, stride);
    else
        scores_avx512_bf16(c, queries, num_queries, begin, end, out, stride);
}
}  // namespace mars::kernels::nearest
