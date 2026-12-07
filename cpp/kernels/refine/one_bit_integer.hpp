#pragma once
// The one-bit refinement's integer kernels, shared by one_bit_vnni.cpp (AVX-512 VNNI) and
// one_bit_avx512bw.cpp (AVX-512 BW): the same query layout, integer sums and float epilogue, with
// the products in either instruction set, so the two return the same scores bit for bit. Each of
// the two files is compiled for its own instruction set, so everything here has internal linkage
// and the two copies never mix.
//
// Per query token q and document token t the kernels compute the exact integer sum_d b_td q_qd,
// with b_td the token's sign bits as 0/1 bytes (expand) and q the query quantized per token as
// residual_int::build_layout does with code bits 0 (int8, or int16 as 256 high + low bytes).
// Query tokens are lanes: 16 per register, a query group. The bytes of 4 dimensions of the 16
// query tokens are 64 contiguous bytes of the layout's AMX B tiles (lane n's 4 bytes at 4n), and
// the document token's 4 bytes of the same dimensions are broadcast to all 16 lanes:
//   VNNI: dpbusd(acc, b, q) adds, per int32 lane n, sum_{i<4} b[i] (unsigned) q[4n + i] (signed).
//   AVX-512 BW: maddubs(b, q) gives, per int16 lane, b[i] q[i] + b[i + 1] q[i + 1], at most 256 in
//     magnitude as b is 0 or 1 (so the instruction's saturation never applies). These are summed
//     in int16 over at most 64 steps of 4 dimensions (|sum| <= 16384), then madd(sum, 1) adds each
//     int32 lane's two int16 halves: the lane's dpbusd sum. Two instructions where VNNI has one,
//     the add on another port.
// Document tokens form a register tile of TB tokens times G query groups, TB = 12 for the int8
// query (24 accumulators for two groups) and 6 for int16 (high and low bytes, VNNI only).
#include <immintrin.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include "kernels/rerank/residual_int_avx512.hpp"

namespace mars::kernels {
namespace {
using namespace residual_int;

// Tokens [0, count) of token-major sign codes as 0/1 bytes: dim bytes per token, byte d is
// dimension d.
inline void expand(const uint8_t* codes, size_t count, size_t dim, uint8_t* out) {
    const __m512i one = _mm512_set1_epi8(1);
    const size_t words = dim / 64;
    for (size_t t = 0; t < count; ++t)
        for (size_t k = 0; k < words; ++k) {
            uint64_t w;
            std::memcpy(&w, codes + t * (dim / 8) + 8 * k, 8);
            // The word as a 64-lane byte mask: maskz_mov puts 1 in byte i where bit i is set.
            _mm512_store_si512(out + t * dim + 64 * k,
                               _mm512_maskz_mov_epi8(_cvtu64_mask64(w), one));
        }
}

// Steps of 4 dimensions summed in int16 before widening (AVX-512 BW): 64 x 256 < 2^15.
constexpr size_t kInt16Steps = 64;

// acc[g][t] = the integer sums of TB document tokens (bytes: expand's rows) with the 16 query
// tokens of group g, from one query byte stream: `query` is group g0's bytes in the layout's high
// or low tiles, group_bytes apart per group.
template <int G, int TB, bool Vnni>
inline void products(const int8_t* query,
                     size_t group_bytes,
                     size_t dim,
                     const uint8_t* bytes,
                     __m512i (&acc)[G][TB]) {
    if constexpr (Vnni) {
        for (int g = 0; g < G; ++g)
            for (int t = 0; t < TB; ++t)
                acc[g][t] = _mm512_setzero_si512();
        for (size_t c = 0; c < dim / 4; ++c) {
            __m512i q[G];  // loaded once, reused by the TB tokens
            for (int g = 0; g < G; ++g)
                q[g] = _mm512_load_si512(query + g * group_bytes + 64 * c);
            for (int t = 0; t < TB; ++t) {
                int32_t four;
                std::memcpy(&four, bytes + t * dim + 4 * c, 4);
                const __m512i b = _mm512_set1_epi32(four);
                for (int g = 0; g < G; ++g)
                    acc[g][t] = _mm512_dpbusd_epi32(acc[g][t], b, q[g]);
            }
        }
    } else {
        const __m512i ones = _mm512_set1_epi16(1);
        // Steps [first, last) summed in int16 into part.
        auto steps = [&](size_t first, size_t last, __m512i(&part)[G][TB]) {
            for (int g = 0; g < G; ++g)
                for (int t = 0; t < TB; ++t)
                    part[g][t] = _mm512_setzero_si512();
            for (size_t c = first; c < last; ++c) {
                __m512i q[G];
                for (int g = 0; g < G; ++g)
                    q[g] = _mm512_load_si512(query + g * group_bytes + 64 * c);
                for (int t = 0; t < TB; ++t) {
                    int32_t four;
                    std::memcpy(&four, bytes + t * dim + 4 * c, 4);
                    const __m512i b = _mm512_set1_epi32(four);
                    for (int g = 0; g < G; ++g)
                        part[g][t] = _mm512_add_epi16(part[g][t], _mm512_maddubs_epi16(b, q[g]));
                }
            }
        };
        __m512i part[G][TB];
        if (dim / 4 <= kInt16Steps) {  // up to 256 dimensions: one pass, acc not live during it
            steps(0, dim / 4, part);
            for (int g = 0; g < G; ++g)
                for (int t = 0; t < TB; ++t)
                    acc[g][t] = _mm512_madd_epi16(part[g][t], ones);
            return;
        }
        for (int g = 0; g < G; ++g)
            for (int t = 0; t < TB; ++t)
                acc[g][t] = _mm512_setzero_si512();
        for (size_t c = 0; c < dim / 4; c += kInt16Steps) {
            steps(c, std::min(dim / 4, c + kInt16Steps), part);
            for (int g = 0; g < G; ++g)
                for (int t = 0; t < TB; ++t)
                    acc[g][t] = _mm512_add_epi32(acc[g][t], _mm512_madd_epi16(part[g][t], ones));
        }
    }
}

// TB document tokens against query groups g0 .. g0 + G - 1, folded into best (scores) or top
// (integer sums, constant factor). Q8: int8 query, else high and low bytes (total = 256 high +
// low per query lane). Then (total s_q - cb1_q) f_t (finish), maxima over the tokens.
template <int G, int TB, bool Q8, bool Constant, bool Vnni>
inline void tile(const query_layout& L,
                 size_t g0,
                 const uint8_t* bytes,
                 const float* factors,
                 __m512* best,
                 __m512i* top) {
    const size_t dim = L.dim, group_bytes = dim / 64 * 1024;
    __m512i hi[G][TB], lo[G][Q8 ? 1 : TB];
    products<G, TB, Vnni>(L.high.data() + g0 * group_bytes, group_bytes, dim, bytes, hi);
    if constexpr (!Q8)
        products<G, TB, Vnni>(L.low.data() + g0 * group_bytes, group_bytes, dim, bytes, lo);
    for (int g = 0; g < G; ++g) {
        const __m512 s = _mm512_load_ps(L.scale.data() + 16 * (g0 + g));
        const __m512 cb = _mm512_load_ps(L.cb1_lanes.data() + 16 * (g0 + g));
        for (int t = 0; t < TB; ++t) {
            const __m512i total =
                Q8 ? hi[g][t] : _mm512_add_epi32(_mm512_slli_epi32(hi[g][t], 8), lo[g][t]);
            if constexpr (Constant)
                top[g] = _mm512_max_epi32(top[g], total);
            else
                finish(total, s, cb, factors[t], best[g]);
        }
    }
}

// All `count` tokens in register tiles of TB, then the rest as one smaller tile.
template <int G, bool Q8, bool Constant, bool Vnni>
inline void tokens(const query_layout& L,
                   size_t g0,
                   const uint8_t* bytes,
                   const float* factors,
                   size_t count,
                   __m512* best,
                   __m512i* top) {
    constexpr int TB = Q8 ? 12 : 6;
    size_t t = 0;
    for (; t + TB <= count; t += TB)
        tile<G, TB, Q8, Constant, Vnni>(
            L, g0, bytes + t * L.dim, Constant ? nullptr : factors + t, best, top);
    const uint8_t* b = bytes + t * L.dim;
    const float* f = Constant ? nullptr : factors + t;
    partial_tile<TB>(count - t,
                     [&]<int N>() { tile<G, N, Q8, Constant, Vnni>(L, g0, b, f, best, top); });
}

// The document's MaxSim over all query groups, two at a time; throws on a nonfinite score.
template <bool Q8, bool Constant, bool Vnni>
float maxsim(const query_layout& L, const uint8_t* bytes, const float* factors, size_t count) {
    const size_t num_query_tokens = L.num_query_tokens, groups = L.lanes / 16;
    float sum = 0;
    __mmask16 bad = 0;
    for (size_t g0 = 0; g0 < groups; g0 += 2) {
        __m512 best[2] = {_mm512_set1_ps(-std::numeric_limits<float>::infinity()),
                          _mm512_set1_ps(-std::numeric_limits<float>::infinity())};
        __m512i top[2] = {_mm512_set1_epi32(std::numeric_limits<int32_t>::min()),
                          _mm512_set1_epi32(std::numeric_limits<int32_t>::min())};
        const size_t pair = std::min<size_t>(2, groups - g0);
        if (pair == 2)
            tokens<2, Q8, Constant, Vnni>(L, g0, bytes, factors, count, best, top);
        else
            tokens<1, Q8, Constant, Vnni>(L, g0, bytes, factors, count, best, top);
        for (size_t g = 0; g < pair; ++g) {
            // Constant factor: sum * s - cb grows with the sum (s > 0), as in one_bit_maxsim_amx.
            if constexpr (Constant)
                best[g] = _mm512_fmsub_ps(_mm512_cvtepi32_ps(top[g]),
                                          _mm512_load_ps(L.scale.data() + 16 * (g0 + g)),
                                          _mm512_load_ps(L.cb1_lanes.data() + 16 * (g0 + g)));
            bad |= nonfinite_lanes(best[g]);
            alignas(64) float lanes[16];
            _mm512_store_ps(lanes, best[g]);
            const size_t first = 16 * (g0 + g);
            for (size_t q = first; q < std::min(num_query_tokens, first + 16); ++q)
                sum += lanes[q - first];
        }
    }
    if (bad)
        throw std::runtime_error("nonfinite 1-bit refinement score");
    return sum;
}

// TB tokens (the first at `base`) against query groups g0 .. g0 + G - 1 on the int8 query, folded
// into the running maxima `top` and their tokens `win` (strictly greater: the first token wins a
// tie).
template <int G, int TB, bool Vnni>
inline void argmax_tile(const query_layout& L,
                        size_t g0,
                        const uint8_t* bytes,
                        int32_t base,
                        __m512i* top,
                        __m512i* win) {
    const size_t group_bytes = L.dim / 64 * 1024;
    __m512i acc[G][TB];
    products<G, TB, Vnni>(L.high.data() + g0 * group_bytes, group_bytes, L.dim, bytes, acc);
    // Tokens in order; gt: the query lanes this token beats strictly, which take its sum and id.
    for (int t = 0; t < TB; ++t)
        for (int g = 0; g < G; ++g) {
            const __mmask16 gt = _mm512_cmpgt_epi32_mask(acc[g][t], top[g]);
            top[g] = _mm512_mask_mov_epi32(top[g], gt, acc[g][t]);
            win[g] = _mm512_mask_mov_epi32(win[g], gt, _mm512_set1_epi32(base + t));
        }
}

template <int G, bool Vnni>
inline void argmax_tokens(const query_layout& L,
                          size_t g0,
                          const uint8_t* bytes,
                          size_t count,
                          __m512i* top,
                          __m512i* win) {
    constexpr int TB = 12;
    size_t t = 0;
    for (; t + TB <= count; t += TB)
        argmax_tile<G, TB, Vnni>(L, g0, bytes + t * L.dim, int32_t(t), top, win);
    const uint8_t* b = bytes + t * L.dim;
    const int32_t base = int32_t(t);
    partial_tile<TB>(count - t,
                     [&]<int N>() { argmax_tile<G, N, Vnni>(L, g0, b, base, top, win); });
}

// Validates the layout: one-bit, dim a multiple of 64, an int8 or (VNNI) int16 query.
inline void check_refine_input(const query_layout& L, const uint8_t* codes, bool int16_query) {
    if (!L.num_query_tokens || L.dim % 64 || L.bits != 0 || !codes ||
        (L.query_bits != 8 && !(int16_query && L.query_bits == 16)))
        throw std::invalid_argument("invalid 1-bit integer refinement input");
}

// The MaxSim of `count` tokens of token-major sign codes; check_refine_input first.
template <bool Vnni>
float one_bit_maxsim(const query_layout& L,
                     const uint8_t* codes,
                     const float* factors,
                     size_t count) {
    thread_local aligned_vector_64<uint8_t> bytes;
    if (bytes.size() < count * L.dim)
        bytes.resize(count * L.dim);
    // Reached once, through pointers (as in refine/one_bit_amx.cpp): with -fPIC a thread_local
    // access is a __tls_get_addr call, which in a loop spills the vector registers around it.
    uint8_t* const token_bytes = bytes.data();
    expand(codes, count, L.dim, token_bytes);
    if (L.query_bits == 8)
        return factors ? maxsim<true, false, Vnni>(L, token_bytes, factors, count)
                       : maxsim<true, true, Vnni>(L, token_bytes, nullptr, count);
    if constexpr (Vnni)
        return factors ? maxsim<false, false, Vnni>(L, token_bytes, factors, count)
                       : maxsim<false, true, Vnni>(L, token_bytes, nullptr, count);
    throw std::invalid_argument("the AVX-512 BW refinement takes the int8 query");
}

// Each query token's winning document token on the int8 query; check_refine_input first.
template <bool Vnni>
void one_bit_argmax(const query_layout& L, const uint8_t* codes, size_t count, int32_t* winner) {
    if (L.query_bits != 8)
        throw std::invalid_argument("the 1-bit argmax needs the int8 query");
    thread_local aligned_vector_64<uint8_t> bytes;
    if (bytes.size() < count * L.dim)
        bytes.resize(count * L.dim);
    uint8_t* const token_bytes = bytes.data();
    expand(codes, count, L.dim, token_bytes);
    const size_t groups = L.lanes / 16;
    for (size_t g0 = 0; g0 < groups; g0 += 2) {
        __m512i top[2] = {_mm512_set1_epi32(std::numeric_limits<int32_t>::min()),
                          _mm512_set1_epi32(std::numeric_limits<int32_t>::min())};
        __m512i win[2] = {_mm512_set1_epi32(-1), _mm512_set1_epi32(-1)};
        const size_t pair = std::min<size_t>(2, groups - g0);
        if (pair == 2)
            argmax_tokens<2, Vnni>(L, g0, token_bytes, count, top, win);
        else
            argmax_tokens<1, Vnni>(L, g0, token_bytes, count, top, win);
        for (size_t g = 0; g < pair; ++g) {
            alignas(64) int32_t lanes[16];
            _mm512_store_si512(lanes, win[g]);
            const size_t first = 16 * (g0 + g);
            for (size_t q = first; q < std::min(L.num_query_tokens, first + 16); ++q)
                winner[q] = lanes[q - first];
        }
    }
}
}  // namespace
}  // namespace mars::kernels
