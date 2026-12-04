// See one_bit_vnni.hpp. Compiled with -mavx512vnni -mavx512bw.
#include "kernels/refine/one_bit_vnni.hpp"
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
void expand(const uint8_t* codes, size_t count, size_t dim, uint8_t* out) {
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

// 32-token FastScan blocks (32 bytes per pair of 4-dimension codebooks) as 0/1 bytes,
// codebook-major per block: block b, codebook c (dimensions 4c .. 4c + 3), token j of the block
// at out[b * 32 dim + 128 c + 4 j]. Byte i of a codebook's 16 bytes holds token
// (i % 2) * 8 + i / 2 in its low nibble and that token + 16 in its high nibble
// (rabitq::fastscan::pack_codes). Two dword permutes per 16 tokens (AVX-512 F), as the AMX
// kernel's build_rows.
void decode_blocks(const uint8_t* blocks, size_t count, size_t dim, uint8_t* out) {
    const __m512i lanes = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    alignas(64) uint32_t t[16];
    for (uint32_t x = 0; x < 16; ++x)
        t[x] = (x & 1) | ((x >> 1 & 1) << 8) | ((x >> 2 & 1) << 16) | ((x >> 3 & 1) << 24);
    const __m512i table = _mm512_load_si512(t), fifteen = _mm512_set1_epi32(15);
    const size_t block_bytes = 4 * dim;  // 32 tokens x dim / 8
    for (size_t b = 0; b * 32 < count; ++b) {
        const uint8_t* block = blocks + b * block_bytes;
        uint8_t* o = out + b * 32 * dim;
        const bool second = count - 32 * b > 16;  // tokens 16 .. 31 of this block exist
        for (size_t c = 0; c < dim / 4; ++c) {
            // Codebook c's 16 bytes widened to dwords, permuted so dword n holds token n's byte.
            // Its low nibble (token n) and high nibble (token n + 16) each select a table dword,
            // the 4 bits as 0/1 bytes.
            const __m512i packed = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                reinterpret_cast<const __m128i*>(block + (c / 2) * 32 + (c % 2) * 16)));
            const __m512i bytes = _mm512_permutexvar_epi32(lanes, packed);
            _mm512_store_si512(o + 128 * c,
                               _mm512_permutexvar_epi32(_mm512_and_si512(bytes, fifteen), table));
            if (second)
                _mm512_store_si512(
                    o + 128 * c + 64,
                    _mm512_permutexvar_epi32(_mm512_and_si512(_mm512_srli_epi32(bytes, 4), fifteen),
                                             table));
        }
    }
}

// TB document tokens against query groups g0 .. g0 + G - 1, folded into best (scores) or top
// (integer sums, constant factor). Q8: int8 query (one product per 4 dimensions), else high and
// low bytes. Token t's 4 bytes of dimensions 4c .. 4c + 3 are at bytes[t * dim + 4c] (expand)
// or, with Blocks, at bytes[4t + 128c] (decode_blocks, tokens of one block). One accumulator
// register per (query group g, token t): 16 int32 lanes, lane n = query token 16 (g0 + g) + n.
// Per 4 dimensions c:
//   1. the group's query bytes of those dimensions: 64 contiguous bytes of the AMX B layout
//      (query_layout::high or low at 64 c within the group; lane n's 4 bytes at 4n), loaded
//      once and reused by the TB tokens;
//   2. the token's 4 bytes (0/1) of the same dimensions, broadcast to all 16 lanes;
//   3. dpbusd(acc, b, q): per lane n, acc += sum_{i<4} b[i] (unsigned) * q[4n + i] (signed),
//      the query token's sum over the token's set bits among the 4 dimensions.
// After the dim / 4 steps, per (group, token): total = high * 256 + low (int16) =
// sum_d b_td q16_qd per query lane, folded into the group's maxima.
template <int G, int TB, bool Q8, bool Constant, bool Blocks>
inline void tile(const query_layout& L,
                 size_t g0,
                 const uint8_t* bytes,
                 const float* factors,
                 __m512* best,
                 __m512i* top) {
    const size_t dim = L.dim, group_bytes = dim / 64 * 1024;
    const size_t token_step = Blocks ? 4 : dim, chunk_step = Blocks ? 128 : 4;
    const int8_t* high = L.high.data() + g0 * group_bytes;
    const int8_t* low = Q8 ? nullptr : L.low.data() + g0 * group_bytes;
    __m512i hi[G][TB], lo[G][Q8 ? 1 : TB];
    for (int g = 0; g < G; ++g)
        for (int t = 0; t < TB; ++t) {
            hi[g][t] = _mm512_setzero_si512();
            if constexpr (!Q8)
                lo[g][t] = _mm512_setzero_si512();
        }
    for (size_t c = 0; c < dim / 4; ++c) {  // 4 dimensions: 16 query tokens x 4 bytes per group
        __m512i qh[G], ql[G];
        for (int g = 0; g < G; ++g) {  // 1.
            qh[g] = _mm512_load_si512(high + g * group_bytes + 64 * c);
            if constexpr (!Q8)
                ql[g] = _mm512_load_si512(low + g * group_bytes + 64 * c);
        }
        for (int t = 0; t < TB; ++t) {
            int32_t four;  // 2.
            std::memcpy(&four, bytes + t * token_step + chunk_step * c, 4);
            const __m512i b = _mm512_set1_epi32(four);
            for (int g = 0; g < G; ++g) {  // 3.
                hi[g][t] = _mm512_dpbusd_epi32(hi[g][t], b, qh[g]);
                if constexpr (!Q8)
                    lo[g][t] = _mm512_dpbusd_epi32(lo[g][t], b, ql[g]);
            }
        }
    }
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

// All `count` tokens in register tiles of TB, then the rest as one smaller tile. The tile size is
// a template argument, hence the switch.
template <int G, bool Q8, bool Constant, bool Blocks>
void tokens(const query_layout& L,
            size_t g0,
            const uint8_t* bytes,
            const float* factors,
            size_t count,
            __m512* best,
            __m512i* top) {
    // Two groups: 24 accumulators (int8: 12 tokens; int16: 6 tokens x high and low) and 2 or 4
    // query registers.
    constexpr int TB = Q8 ? 12 : 6;
    const size_t token_step = Blocks ? 4 : L.dim;
    size_t t = 0;
    for (; t + TB <= count; t += TB)
        tile<G, TB, Q8, Constant, Blocks>(
            L, g0, bytes + t * token_step, Constant ? nullptr : factors + t, best, top);
    const uint8_t* b = bytes + t * token_step;
    const float* f = Constant ? nullptr : factors + t;
    auto tail = [&]<int N>() {
        if constexpr (N < TB)
            tile<G, N, Q8, Constant, Blocks>(L, g0, b, f, best, top);
    };
    switch (count - t) {
        case 1:
            tail.template operator()<1>();
            break;
        case 2:
            tail.template operator()<2>();
            break;
        case 3:
            tail.template operator()<3>();
            break;
        case 4:
            tail.template operator()<4>();
            break;
        case 5:
            tail.template operator()<5>();
            break;
        case 6:
            tail.template operator()<6>();
            break;
        case 7:
            tail.template operator()<7>();
            break;
        case 8:
            tail.template operator()<8>();
            break;
        case 9:
            tail.template operator()<9>();
            break;
        case 10:
            tail.template operator()<10>();
            break;
        case 11:
            tail.template operator()<11>();
            break;
        default:
            break;
    }
}

// Every token of the document (Blocks: one 32-token block at a time) for the G query groups
// from g0.
template <int G, bool Q8, bool Constant, bool Blocks>
void document(const query_layout& L,
              size_t g0,
              const uint8_t* bytes,
              const float* factors,
              size_t count,
              __m512* best,
              __m512i* top) {
    if constexpr (!Blocks) {
        tokens<G, Q8, Constant, false>(L, g0, bytes, factors, count, best, top);
    } else {
        for (size_t first = 0; first < count; first += 32)
            tokens<G, Q8, Constant, true>(L,
                                          g0,
                                          bytes + first * L.dim,
                                          Constant ? nullptr : factors + first,
                                          std::min<size_t>(32, count - first),
                                          best,
                                          top);
    }
}

// The document's MaxSim over all query groups, two at a time; throws on a nonfinite score.
template <bool Q8, bool Constant, bool Blocks>
float maxsim(const query_layout& L, const uint8_t* bytes, const float* factors, size_t count) {
    const size_t nq = L.nq, groups = L.lanes / 16;
    float sum = 0;
    __mmask16 bad = 0;
    for (size_t g0 = 0; g0 < groups; g0 += 2) {
        __m512 best[2] = {_mm512_set1_ps(-std::numeric_limits<float>::infinity()),
                          _mm512_set1_ps(-std::numeric_limits<float>::infinity())};
        __m512i top[2] = {_mm512_set1_epi32(std::numeric_limits<int32_t>::min()),
                          _mm512_set1_epi32(std::numeric_limits<int32_t>::min())};
        const size_t pair = std::min<size_t>(2, groups - g0);
        if (pair == 2)
            document<2, Q8, Constant, Blocks>(L, g0, bytes, factors, count, best, top);
        else
            document<1, Q8, Constant, Blocks>(L, g0, bytes, factors, count, best, top);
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
            for (size_t q = first; q < std::min(nq, first + 16); ++q)
                sum += lanes[q - first];
        }
    }
    if (bad)
        throw std::runtime_error("nonfinite 1-bit refinement score");
    return sum;
}

template <bool Blocks>
float score(const query_layout& L, const uint8_t* bytes, const float* factors, size_t count) {
    const bool q8 = L.qbits == 8;
    if (factors)
        return q8 ? maxsim<true, false, Blocks>(L, bytes, factors, count)
                  : maxsim<false, false, Blocks>(L, bytes, factors, count);
    return q8 ? maxsim<true, true, Blocks>(L, bytes, nullptr, count)
              : maxsim<false, true, Blocks>(L, bytes, nullptr, count);
}

// one_bit_argmax_vnni: TB tokens (the first at `base`) against query groups g0 .. g0 + G - 1 on
// the int8 query, folded into the running maxima `top` and their tokens `win` (strictly greater:
// the first token wins a tie). The products are tile's, int8 only (one dpbusd per 4 dimensions).
template <int G, int TB>
inline void argmax_tile(const query_layout& L,
                        size_t g0,
                        const uint8_t* bytes,
                        int32_t base,
                        __m512i* top,
                        __m512i* win) {
    const size_t dim = L.dim, group_bytes = dim / 64 * 1024;
    const int8_t* high = L.high.data() + g0 * group_bytes;
    __m512i acc[G][TB];
    for (int g = 0; g < G; ++g)
        for (int t = 0; t < TB; ++t)
            acc[g][t] = _mm512_setzero_si512();
    for (size_t c = 0; c < dim / 4; ++c) {
        __m512i qh[G];
        for (int g = 0; g < G; ++g)
            qh[g] = _mm512_load_si512(high + g * group_bytes + 64 * c);
        for (int t = 0; t < TB; ++t) {
            int32_t four;
            std::memcpy(&four, bytes + t * dim + 4 * c, 4);
            const __m512i b = _mm512_set1_epi32(four);
            for (int g = 0; g < G; ++g)
                acc[g][t] = _mm512_dpbusd_epi32(acc[g][t], b, qh[g]);
        }
    }
    // Tokens in order; gt: the query lanes this token beats strictly, which take its sum and id.
    for (int t = 0; t < TB; ++t)
        for (int g = 0; g < G; ++g) {
            const __mmask16 gt = _mm512_cmpgt_epi32_mask(acc[g][t], top[g]);
            top[g] = _mm512_mask_mov_epi32(top[g], gt, acc[g][t]);
            win[g] = _mm512_mask_mov_epi32(win[g], gt, _mm512_set1_epi32(base + t));
        }
}

template <int G>
void argmax_tokens(const query_layout& L,
                   size_t g0,
                   const uint8_t* bytes,
                   size_t count,
                   __m512i* top,
                   __m512i* win) {
    constexpr int TB = 12;
    size_t t = 0;
    for (; t + TB <= count; t += TB)
        argmax_tile<G, TB>(L, g0, bytes + t * L.dim, int32_t(t), top, win);
    const uint8_t* b = bytes + t * L.dim;
    const int32_t base = int32_t(t);
    auto tail = [&]<int N>() {
        if constexpr (N < TB)
            argmax_tile<G, N>(L, g0, b, base, top, win);
    };
    switch (count - t) {
        case 1:
            tail.template operator()<1>();
            break;
        case 2:
            tail.template operator()<2>();
            break;
        case 3:
            tail.template operator()<3>();
            break;
        case 4:
            tail.template operator()<4>();
            break;
        case 5:
            tail.template operator()<5>();
            break;
        case 6:
            tail.template operator()<6>();
            break;
        case 7:
            tail.template operator()<7>();
            break;
        case 8:
            tail.template operator()<8>();
            break;
        case 9:
            tail.template operator()<9>();
            break;
        case 10:
            tail.template operator()<10>();
            break;
        case 11:
            tail.template operator()<11>();
            break;
        default:
            break;
    }
}

// Validates the layout (one-bit, dim a multiple of 64, int8 or int16 query) and the CPU.
void check(const query_layout& L, const uint8_t* codes) {
    if (!L.nq || L.dim % 64 || L.bits != 0 || !codes || (L.qbits != 8 && L.qbits != 16))
        throw std::invalid_argument("invalid 1-bit VNNI refinement input");
    if (!residual_vnni_available())
        throw std::runtime_error("AVX-512 VNNI is not available");
}
}  // namespace

float one_bit_maxsim_vnni(const query_layout& L,
                          const uint8_t* codes,
                          const float* factors,
                          size_t count) {
    if (!count)
        return -std::numeric_limits<float>::infinity() * float(L.nq);
    check(L, codes);
    thread_local aligned_vector_64<uint8_t> bytes;
    if (bytes.size() < count * L.dim)
        bytes.resize(count * L.dim);
    expand(codes, count, L.dim, bytes.data());
    return score<false>(L, bytes.data(), factors, count);
}

float one_bit_maxsim_vnni_blocks(const query_layout& L,
                                 const uint8_t* blocks,
                                 const float* factors,
                                 size_t count) {
    if (!count)
        return -std::numeric_limits<float>::infinity() * float(L.nq);
    check(L, blocks);
    thread_local aligned_vector_64<uint8_t> bytes;
    const size_t padded = (count + 31) / 32 * 32;
    if (bytes.size() < padded * L.dim)
        bytes.resize(padded * L.dim);
    decode_blocks(blocks, count, L.dim, bytes.data());
    return score<true>(L, bytes.data(), factors, count);
}

void one_bit_argmax_vnni(const query_layout& L,
                         const uint8_t* codes,
                         size_t count,
                         int32_t* winner) {
    if (!count)
        return std::fill(winner, winner + L.nq, -1);
    check(L, codes);
    if (L.qbits != 8)
        throw std::invalid_argument("1-bit VNNI argmax needs the int8 query");
    thread_local aligned_vector_64<uint8_t> bytes;
    if (bytes.size() < count * L.dim)
        bytes.resize(count * L.dim);
    expand(codes, count, L.dim, bytes.data());
    const size_t groups = L.lanes / 16;
    for (size_t g0 = 0; g0 < groups; g0 += 2) {
        __m512i top[2] = {_mm512_set1_epi32(std::numeric_limits<int32_t>::min()),
                          _mm512_set1_epi32(std::numeric_limits<int32_t>::min())};
        __m512i win[2] = {_mm512_set1_epi32(-1), _mm512_set1_epi32(-1)};
        const size_t pair = std::min<size_t>(2, groups - g0);
        if (pair == 2)
            argmax_tokens<2>(L, g0, bytes.data(), count, top, win);
        else
            argmax_tokens<1>(L, g0, bytes.data(), count, top, win);
        for (size_t g = 0; g < pair; ++g) {
            alignas(64) int32_t lanes[16];
            _mm512_store_si512(lanes, win[g]);
            const size_t first = 16 * (g0 + g);
            for (size_t q = first; q < std::min(L.nq, first + 16); ++q)
                winner[q] = lanes[q - first];
        }
    }
}
}  // namespace mars::kernels
