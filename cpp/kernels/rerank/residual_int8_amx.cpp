// Integer residual rerank on AMX-INT8 (Sapphire Rapids and later): tdpbusd of unsigned code bytes
// (rows = 16 document tokens, 64 dimensions per tile) against signed query bytes (16 query
// tokens). The int16 query is split as q16 = 256 high + low, so the int32 results equal the VNNI
// backend's:
//   4-bit: c = 16 sign + code fits a byte: sum = 256 C.high + C.low
//   8-bit: sign and code bytes separately: sum = 256 (256 S.high + S.low + C.high) + C.low
// With an int8 query (query_layout qbits 8) there is one query tile:
//   4-bit: sum = C;  8-bit: sum = 256 S + C  (half the tdpbusd).
// C.x, S.x: the int32 dot products of the code bytes (C) or 0/1 sign bytes (S) with the query
// bytes x (high, low). Tile shapes and the tdpbusd operand layout: residual_int8_amx_tiles.hpp.
// This file is compiled with -mamx-tile -mamx-int8; call only after residual_amx_available().
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include "core/query.hpp"
#include "kernels/rerank/residual_int8_amx_tiles.hpp"
#include "kernels/rerank/residual_int_avx512.hpp"

namespace mars::kernels {
namespace {
using namespace residual_int;
using namespace amx_tiles;

// Asks Linux for the AMX tile state (arch_prctl ARCH_REQ_XCOMP_PERM), which it grants per process.
bool request_permission() {
    constexpr long ARCH_REQ_XCOMP_PERM = 0x1023, XFEATURE_XTILEDATA = 18;
    return syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA) == 0;
}

// Decodes the tokens of block b into tile rows ([chunk][16 rows][64 bytes] at `rows`): 4-bit
// values 16 sign + code, or 8-bit sign bytes (0/1; 8-bit codes are loaded from the record). The
// ip16_fxu4 4-bit layout stores 8 bytes per 16 dimensions (low nibbles 0-7, high 8-15); one
// 512-bit load covers 128 dimensions, and a cross-lane permute puts the 8-byte groups back in
// dimension order. Per token t of the block (row t - 16 b of each chunk's tile, so chunk k's row
// is at row + 1024 k), 128 dimensions (two chunks) per step:
//   1. split the 64 packed bytes into their low nibbles `lo` and high nibbles `hi`, one value per
//      byte (and with 15; for hi, the 16-bit shift also moves the next byte's bits into the high
//      nibble, which the and drops). Qword g of lo is dimensions 16 g .. 16 g + 7, qword g of hi
//      16 g + 8 .. 16 g + 15 (from 64 k): group g in halves;
//   2. join the halves: unpacklo and unpackhi_epi64 pair qword i of lo with qword i of hi inside
//      each 128-bit lane, so ul holds groups 0, 2, 4, 6 and uh groups 1, 3, 5, 7, each group's
//      16 bytes in dimension order;
//   3. permutex2var_epi64 picks qwords of (ul, uh) by index (0-7: ul, 8-15: uh): order0 gathers
//      groups 0-3 (chunk k), order1 groups 4-7 (chunk k + 1), in dimension order;
//   4. add 16 to the bytes whose sign bit is set (mask_add: the 64 bits of sign word k, bit j for
//      dimension 64 k + j, select the lanes), giving 16 sign + code in 0..31, and store the 64
//      bytes as the token's tile row.
// 8-bit: the row is the 64 sign bits as bytes (maskz_mov: 1 where the bit is set, else 0).
inline void decode_block(const residual_document& doc, size_t b, size_t chunks, uint8_t* rows) {
    const size_t dim = doc.padded_dim, first = 16 * b, last = std::min(doc.count, first + 16);
    const __m512i fifteen = _mm512_set1_epi8(15), sixteen = _mm512_set1_epi8(16),
                  one = _mm512_set1_epi8(1);
    // _mm512_set_epi64 lists qwords from the highest: output qwords 0-7 take (ul, uh) qwords
    // 0, 1, 8, 9, 2, 3, 10, 11 (groups 0-3) and 4, 5, 12, 13, 6, 7, 14, 15 (groups 4-7).
    const __m512i order0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0),
                  order1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    for (size_t t = first; t < last; ++t) {
        const auto* signs = reinterpret_cast<const uint64_t*>(doc.sign_words + t * dim / 8);
        uint8_t* row = rows + (t - first) * 64;
        if (doc.bits == 4) {
            const uint8_t* record = doc.records + t * (dim / 2);
            size_t k = 0;
            for (; k + 2 <= chunks; k += 2) {
                // 1. Dimensions [64 k, 64 k + 128).
                const __m512i packed = _mm512_loadu_si512(record + 32 * k);
                const __m512i lo = _mm512_and_si512(packed, fifteen);
                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(packed, 4), fifteen);
                const __m512i ul = _mm512_unpacklo_epi64(lo, hi),
                              uh = _mm512_unpackhi_epi64(lo, hi);  // 2.
                __m512i v0 = _mm512_permutex2var_epi64(ul, order0, uh),
                        v1 = _mm512_permutex2var_epi64(ul, order1, uh);
                v0 = _mm512_mask_add_epi8(v0, __mmask64(signs[k]), v0, sixteen);  // 4.
                v1 = _mm512_mask_add_epi8(v1, __mmask64(signs[k + 1]), v1, sixteen);
                _mm512_store_si512(row + k * 1024, v0);
                _mm512_store_si512(row + (k + 1) * 1024, v1);
            }
            if (k < chunks) {  // odd number of 64-dimension chunks
                // The same on 32 bytes (groups 0-3): ul = groups 0, 2 and uh = groups 1, 3 (one
                // per 128-bit lane); permute2x128 0x20 takes the low lanes of ul and uh (groups
                // 0, 1), 0x31 the high lanes (groups 2, 3).
                const __m256i packed =
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(record + 32 * k));
                const __m256i lo = _mm256_and_si256(packed, _mm256_set1_epi8(15));
                const __m256i hi =
                    _mm256_and_si256(_mm256_srli_epi16(packed, 4), _mm256_set1_epi8(15));
                const __m256i ul = _mm256_unpacklo_epi64(lo, hi),
                              uh = _mm256_unpackhi_epi64(lo, hi);
                __m512i v = _mm512_inserti64x4(
                    _mm512_castsi256_si512(_mm256_permute2x128_si256(ul, uh, 0x20)),
                    _mm256_permute2x128_si256(ul, uh, 0x31),
                    1);
                v = _mm512_mask_add_epi8(v, __mmask64(signs[k]), v, sixteen);
                _mm512_store_si512(row + k * 1024, v);
            }
        } else {
            for (size_t k = 0; k < chunks; ++k)
                _mm512_store_si512(row + k * 1024, _mm512_maskz_mov_epi8(__mmask64(signs[k]), one));
        }
    }
}
}  // namespace

bool residual_amx_available() {
    // CPUID.(7,0):EDX bit 24 AMX-TILE, bit 25 AMX-INT8, read directly: clang 18 does not know
    // these names in __builtin_cpu_supports.
    static const bool ok = [] {
        unsigned a, b, c, d;
        if (!__get_cpuid_count(7, 0, &a, &b, &c, &d))
            return false;
        return (d >> 24 & 1) && (d >> 25 & 1) && __builtin_cpu_supports("avx512bw") &&
               request_permission();
    }();
    return ok;
}

namespace {
// residual_maxsim_amx; with `delta` (per query token) also residual_maxsim_bounds_amx's ends
// into ends[0] and ends[2], or with `winner` residual_maxsim_argmax_amx's winning token per
// query token. The bounds and the winners use the optimized loop under every schedule, since the
// naive schedule is a scores-only reference.
// Once per query: the layout L (int16 query split into high and low B tiles, or the int8 `high`
// alone; per-lane scale and cbex). Per document:
//   1. the per-token factors, zeroed padding rows of a partial last block, and the A-tile rows
//      (decode_block: 4-bit values, or 8-bit sign bytes; 8-bit codes are read from the record,
//      a partial last block from `tail`);
//   2. per query group g (16 query lanes; its B tiles from L.high and L.low + 1024 chunks g),
//      per token block (or pair of 4-bit blocks): the chunk loop of tile products (blocks*), the
//      accumulator tiles stored to `acc` (16 rows of 16 int32), and the epilogue, which folds
//      each token row into the group's per-lane maxima `best`;
//   3. the real query lanes' maxima added into the MaxSim (padding lanes dropped).
// Decoding (step 1) runs either before step 2 (decode_first, naive) or inside it, block by block
// during group 0 (optimized); later groups reuse the decoded rows.
float maxsim_amx(const residual_document& doc,
                 const query_object* queries,
                 size_t num_query_tokens,
                 size_t qbits,
                 const query_layout* prepared,
                 const float* delta,
                 float* ends,
                 int32_t* winner = nullptr) {
    check_document(doc, queries, num_query_tokens);
    if (!doc.count) {
        if (ends)
            ends[0] = ends[2] = -std::numeric_limits<float>::infinity() * float(num_query_tokens);
        if (winner)
            std::fill(winner, winner + num_query_tokens, -1);
        return -std::numeric_limits<float>::infinity() * float(num_query_tokens);
    }
    if (!residual_amx_available())
        throw std::runtime_error("AMX-INT8 is not available");
    const size_t dim = doc.padded_dim, chunks = dim / 64, blocks = (doc.count + 15) / 16;
    const bool eight = doc.bits == 8, q8 = qbits == 8;
    const auto& L = layout_or(prepared, queries, num_query_tokens, dim, doc.bits, qbits);
    thread_local aligned_vector_64<uint8_t> rows, tail;
    thread_local std::vector<float> factors;
    if (rows.size() < blocks * chunks * 1024)
        rows.resize(blocks * chunks * 1024);
    factors.resize(doc.count);
    // thread_local buffers are reached once, through a pointer: with -fPIC (libmars, the Python
    // module) each access is a __tls_get_addr call, which inside a loop spills the vector
    // registers around it.
    uint8_t* const tile_rows = rows.data();
    float* const token_factors = factors.data();
    // Zero the padding rows of the last block (rows used .. 15 of each of its chunk tiles).
    const size_t used = doc.count - 16 * (blocks - 1);
    if (used < 16)
        for (size_t k = 0; k < chunks; ++k)
            std::memset(
                tile_rows + ((blocks - 1) * chunks + k) * 1024 + used * 64, 0, (16 - used) * 64);
    load_scales(doc, token_factors);
    // Under the optimized schedule, blocks are decoded just before group 0 first uses them.
    auto decode = [&](size_t block) {
        decode_block(doc, block, chunks, tile_rows + block * chunks * 1024);
    };
    // --amx-schedule (residual.hpp): decode_first and naive decode every block before any tile
    // work. The bounds and argmax forms run naive as decode_first.
    const amx_schedule schedule =
        (delta || winner) && current_amx_schedule() == amx_schedule::kNaive
            ? amx_schedule::kDecodeFirst
            : current_amx_schedule();
    thread_local aligned_vector_64<float> delta_lanes;
    if (delta) {
        delta_lanes.assign(L.lanes, 0.f);
        std::copy(delta, delta + num_query_tokens, delta_lanes.begin());
    }
    const float* const delta_by_lane = delta_lanes.data();
    const __m512 none = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    float wide_sum[2] = {0, 0};
    if (schedule != amx_schedule::kOptimized)
        for (size_t b = 0; b < blocks; ++b)
            decode(b);
    auto decode_once = [&](size_t block) {
        if (schedule == amx_schedule::kOptimized)
            decode(block);
    };
    amx_document d{&doc, dim, chunks, blocks, tile_rows, nullptr};
    if (eight && used < 16) {  // a partial 8-bit block: its codes copied into 16 zero-padded rows
        tail.assign(16 * dim, 0);
        std::memcpy(tail.data(), doc.records + 16 * (blocks - 1) * dim, used * dim);
        d.tail = tail.data();
    }
    // Tiles are configured once per thread and left configured.
    thread_local bool configured = false;
    if (!configured) {
        configure();
        configured = true;
    }
    const size_t groups = L.lanes / 16;
    alignas(64) int32_t acc[4][16][16];
    float sum = 0;
    __mmask16 bad = 0;
    // naive: one block per tile product, every score stored, then MaxSim.
    if (schedule == amx_schedule::kNaive) {
        thread_local aligned_vector_64<float> matrix;  // [token][16 query lanes] of one query group
        if (matrix.size() < blocks * 256)
            matrix.resize(blocks * 256);
        float* const token_scores = matrix.data();
        for (size_t g = 0; g < groups; ++g) {
            const __m512 s = _mm512_load_ps(L.scale.data() + 16 * g),
                         cb = _mm512_load_ps(L.cbex_lanes.data() + 16 * g);
            const int8_t* high = L.high.data() + g * chunks * 1024;
            const int8_t* low = q8 ? nullptr : L.low.data() + g * chunks * 1024;
            for (size_t b = 0; b < blocks; ++b) {
                const size_t n = std::min<size_t>(16, doc.count - 16 * b);
                float* out = token_scores + 256 * b;
                const float* f = token_factors + 16 * b;
                if (q8 && eight) {
                    blocks8_q8(d, b, high);
                    _tile_stored(0, acc[0], 64);
                    _tile_stored(1, acc[1], 64);
                    epilogue_store<true, true>(acc, n, f, s, cb, out);
                } else if (q8) {
                    blocks4_single_q8(d, b, high);
                    _tile_stored(0, acc[0], 64);
                    epilogue_store<false, true>(acc, n, f, s, cb, out);
                } else if (eight) {
                    blocks8(d, b, high, low);
                    _tile_stored(0, acc[0], 64);
                    _tile_stored(1, acc[1], 64);
                    _tile_stored(2, acc[2], 64);
                    _tile_stored(3, acc[3], 64);
                    epilogue_store<true>(acc, n, f, s, cb, out);
                } else {
                    blocks4_single(d, b, high, low);
                    _tile_stored(0, acc[0], 64);
                    _tile_stored(1, acc[1], 64);
                    epilogue_store<false>(acc, n, f, s, cb, out);
                }
            }
            // The MaxSim pass: per query lane, the maximum over the stored token rows.
            __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
            for (size_t r = 0; r < doc.count; ++r)
                best = _mm512_max_ps(best, _mm512_load_ps(token_scores + 16 * r));
            bad |= nonfinite_lanes(best);
            alignas(64) float lanes[16];
            _mm512_store_ps(lanes, best);
            for (size_t q = 16 * g; q < std::min(num_query_tokens, 16 * g + 16); ++q)
                sum += lanes[q - 16 * g];
        }
        if (bad)
            throw std::runtime_error("nonfinite disk residual score");
        return sum;
    }
    for (size_t g = 0; g < groups; ++g) {
        // 2. Query group g, lanes 16 g .. 16 g + 15: their scales s_q, cbex_q and B tiles.
        const __m512 s = _mm512_load_ps(L.scale.data() + 16 * g),
                     cb = _mm512_load_ps(L.cbex_lanes.data() + 16 * g);
        const int8_t* high = L.high.data() + g * chunks * 1024;
        const int8_t* low = q8 ? nullptr : L.low.data() + g * chunks * 1024;
        __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        widened_lanes widened{delta ? _mm512_load_ps(delta_by_lane + 16 * g) : none, none, none};
        widened_lanes* w = delta ? &widened : nullptr;
        __m512i token = _mm512_setzero_si512();
        __m512i* tk = winner ? &token : nullptr;
        size_t b = 0;
        if (q8 && eight) {
            for (; b < blocks; ++b) {
                if (g == 0)
                    decode_once(b);
                blocks8_q8(d, b, high);
                // Accumulator tile i to acc[i]: 16 rows of 16 int32, 64 bytes apart.
                _tile_stored(0, acc[0], 64);
                _tile_stored(1, acc[1], 64);
                epilogue<true, true>(acc,
                                     std::min<size_t>(16, doc.count - 16 * b),
                                     token_factors + 16 * b,
                                     s,
                                     cb,
                                     best,
                                     w,
                                     tk,
                                     int32_t(16 * b));
            }
        } else if (q8) {
            for (; b + 2 <= blocks; b += 2) {
                if (g == 0) {
                    decode_once(b);
                    decode_once(b + 1);
                }
                blocks4_pair_q8(d, b, high);
                _tile_stored(0, acc[0], 64);
                _tile_stored(2, acc[2], 64);
                // Block b from acc[0]; block b + 1 from acc + 2, which puts its accumulator in
                // the epilogue's acc[0] position.
                epilogue<false, true>(
                    acc, 16, token_factors + 16 * b, s, cb, best, w, tk, int32_t(16 * b));
                epilogue<false, true>(acc + 2,
                                      std::min<size_t>(16, doc.count - 16 * (b + 1)),
                                      token_factors + 16 * (b + 1),
                                      s,
                                      cb,
                                      best,
                                      w,
                                      tk,
                                      int32_t(16 * (b + 1)));
            }
            if (b < blocks) {
                if (g == 0)
                    decode_once(b);
                blocks4_single_q8(d, b, high);
                _tile_stored(0, acc[0], 64);
                epilogue<false, true>(acc,
                                      doc.count - 16 * b,
                                      token_factors + 16 * b,
                                      s,
                                      cb,
                                      best,
                                      w,
                                      tk,
                                      int32_t(16 * b));
            }
        } else if (eight) {
            for (; b < blocks; ++b) {
                if (g == 0)
                    decode_once(b);
                blocks8(d, b, high, low);
                _tile_stored(0, acc[0], 64);
                _tile_stored(1, acc[1], 64);
                _tile_stored(2, acc[2], 64);
                _tile_stored(3, acc[3], 64);
                epilogue<true>(acc,
                               std::min<size_t>(16, doc.count - 16 * b),
                               token_factors + 16 * b,
                               s,
                               cb,
                               best,
                               w,
                               tk,
                               int32_t(16 * b));
            }
        } else {
            for (; b + 2 <= blocks; b += 2) {
                if (g == 0) {
                    decode_once(b);
                    decode_once(b + 1);
                }
                blocks4_pair(d, b, high, low);
                _tile_stored(0, acc[0], 64);
                _tile_stored(1, acc[1], 64);
                _tile_stored(2, acc[2], 64);
                _tile_stored(3, acc[3], 64);
                // Block b from acc[0] and acc[1] (high, low); block b + 1 from acc + 2, so
                // acc[2] and acc[3].
                epilogue<false>(
                    acc, 16, token_factors + 16 * b, s, cb, best, w, tk, int32_t(16 * b));
                epilogue<false>(acc + 2,
                                std::min<size_t>(16, doc.count - 16 * (b + 1)),
                                token_factors + 16 * (b + 1),
                                s,
                                cb,
                                best,
                                w,
                                tk,
                                int32_t(16 * (b + 1)));
            }
            if (b < blocks) {
                if (g == 0)
                    decode_once(b);
                blocks4_single(d, b, high, low);
                _tile_stored(0, acc[0], 64);
                _tile_stored(1, acc[1], 64);
                epilogue<false>(acc,
                                doc.count - 16 * b,
                                token_factors + 16 * b,
                                s,
                                cb,
                                best,
                                w,
                                tk,
                                int32_t(16 * b));
            }
        }
        // 3. The group's maxima (one per query lane) into the sum, real query tokens only.
        bad |= nonfinite_lanes(best);
        alignas(64) float lanes[16];
        _mm512_store_ps(lanes, best);
        for (size_t q = 16 * g; q < std::min(num_query_tokens, 16 * g + 16); ++q)
            sum += lanes[q - 16 * g];
        if (winner) {
            alignas(64) int32_t index[16];
            _mm512_store_si512(index, token);
            for (size_t q = 16 * g; q < std::min(num_query_tokens, 16 * g + 16); ++q)
                winner[q] = index[q - 16 * g];
        }
        if (w) {
            alignas(64) float ends[2][16];
            _mm512_store_ps(ends[0], widened.lo);
            _mm512_store_ps(ends[1], widened.hi);
            for (int e = 0; e < 2; ++e)
                for (size_t q = 16 * g; q < std::min(num_query_tokens, 16 * g + 16); ++q)
                    wide_sum[e] += ends[e][q - 16 * g];
        }
    }
    if (bad)
        throw std::runtime_error("nonfinite disk residual score");
    if (ends)
        ends[0] = wide_sum[0], ends[2] = wide_sum[1];
    return sum;
}
}  // namespace

float residual_maxsim_amx(const residual_document& doc,
                          const query_object* queries,
                          size_t num_query_tokens,
                          size_t qbits,
                          const query_layout* prepared) {
    return maxsim_amx(doc, queries, num_query_tokens, qbits, prepared, nullptr, nullptr);
}

void residual_maxsim_bounds_amx(const residual_document& doc,
                                const query_object* queries,
                                size_t num_query_tokens,
                                size_t qbits,
                                const float* delta,
                                const query_layout* prepared,
                                float out[3]) {
    out[1] = maxsim_amx(doc, queries, num_query_tokens, qbits, prepared, delta, out);
}

float residual_maxsim_argmax_amx(const residual_document& doc,
                                 const query_object* queries,
                                 size_t num_query_tokens,
                                 size_t qbits,
                                 const query_layout* prepared,
                                 int32_t* winner) {
    return maxsim_amx(doc, queries, num_query_tokens, qbits, prepared, nullptr, nullptr, winner);
}

}  // namespace mars::kernels
