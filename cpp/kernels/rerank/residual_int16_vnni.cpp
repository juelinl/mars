// Integer residual rerank on AVX-512 VNNI: vpdpwssd of int16 codes (2^bits sign + code, <= 511)
// against the int16 query, 16 query tokens per register, 2 dimensions per instruction: 4
// instructions per (query token, document token) pair at D = 128, against 8 FMAs in the float
// blocked kernel.
// _mm512_dpwssd_epi32(acc, a, b): each of the 16 int32 lanes of acc gains a0 b0 + a1 b1, the
// products of the lane's two int16 halves (a0, a1 of a; b0, b1 of b), both signed ("ss"), summed
// in int32 without saturation. Here a is the query pair register (lane q: query token q's q16 at
// dimensions 2 p, 2 p + 1; query_layout::pairs, built once per query) and b the document token's
// code pair at the same dimensions, broadcast to all lanes. Codes and query are both signed
// int16, so there is no bias correction. A document's codes are decoded to int16 once (decode),
// then re-read for each pair of query groups.
// 4-bit codes against at most 16 query tokens take a byte path instead (byte_path): each value
// 2^4 sign + code (0..31) fits a byte, so the token is decoded to bytes as the AMX kernel decodes
// it (decode_bytes) and multiplied with vpdpbusd against the query's int8 high and low bytes
// (q16 = 256 high + low, the AMX B tiles of the same layout): per 4 dimensions one broadcast
// feeds two products, where the int16 path broadcasts per 2 dimensions. The int32 sums are the
// same, so are the scores.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include "core/query.hpp"
#include "kernels/rerank/residual_int_avx512.hpp"

namespace mars::kernels {
// The integer backends' shared pieces (residual_int_avx512.hpp, query_layout.hpp).
namespace residual_int {
void check_document(const residual_document& doc,
                    const query_object* queries,
                    size_t num_query_tokens) {
    if (doc.bits != 4 && doc.bits != 8)
        throw std::invalid_argument("residual kernels support 4- or 8-bit codes");
    if (!queries || !num_query_tokens || (doc.count && (!doc.records || !doc.sign_words)) ||
        doc.padded_dim % 64)
        throw std::invalid_argument("invalid residual document");
}

void load_scales(const residual_document& doc, float* out) {
    std::memcpy(
        out, doc.records + doc.count * (doc.padded_dim * doc.bits / 8), doc.count * sizeof(float));
    bool ok = true;
    for (size_t t = 0; t < doc.count; ++t)
        ok &= out[t] >= 0 && out[t] <= std::numeric_limits<float>::max();  // 0: zero vector
    if (!ok)
        throw std::runtime_error("invalid disk residual factor");
}

const query_layout& layout_for(
    const query_object* queries, size_t num_query_tokens, size_t dim, size_t bits, size_t qbits) {
    thread_local query_layout c;
    bool same = c.num_query_tokens == num_query_tokens && c.dim == dim && c.bits == bits &&
                c.query_bits == qbits;
    for (size_t q = 0; same && q < num_query_tokens; ++q)
        same =
            !std::memcmp(c.rows.data() + q * dim, queries[q].rotated_query, dim * sizeof(float)) &&
            !std::memcmp(&c.cbex[q], &queries[q].cbex_sumq, sizeof(float));
    if (same)
        return c;
    build_layout(queries, num_query_tokens, dim, bits, c, qbits);
    return c;
}

const query_layout& layout_or(const query_layout* prepared,
                              const query_object* queries,
                              size_t num_query_tokens,
                              size_t dim,
                              size_t bits,
                              size_t qbits) {
    if (!prepared)
        return layout_for(queries, num_query_tokens, dim, bits, qbits);
    if (prepared->num_query_tokens != num_query_tokens || prepared->dim != dim ||
        prepared->bits != bits || prepared->query_bits != qbits)
        throw std::invalid_argument("prepared rerank layout does not match the query or document");
    return *prepared;
}

namespace {
// The largest quantized query magnitude for `bits`-bit codes (build_layout).
int64_t query_max(size_t dim, size_t bits, size_t qbits) {
    const int64_t top = (int64_t(2) << bits) - 1;
    // 32639 = 127 * 256 + 127: AMX's high byte (q16 + 128) >> 8 stays in int8.
    const int64_t bound = ((int64_t(1) << 31) - 1) / (top * int64_t(dim)) - 128;
    if (bound < 256)
        throw std::invalid_argument("dimension too large for integer residual queries");
    return qbits == 8 ? 127 : std::min<int64_t>(32639, bound);
}
}  // namespace

void rebit_layout(const query_layout& from,
                  const query_object* queries,
                  size_t bits,
                  query_layout& out) {
    const size_t num_query_tokens = from.num_query_tokens, dim = from.dim;
    bool same = from.num_query_tokens &&
                query_max(dim, from.bits, from.query_bits) == query_max(dim, bits, from.query_bits);
    for (size_t q = 0; same && q < num_query_tokens; ++q)
        same =
            !std::memcmp(from.rows.data() + q * dim, queries[q].rotated_query, dim * sizeof(float));
    if (!same)
        return build_layout(queries, num_query_tokens, dim, bits, out, from.query_bits);
    out = from;
    out.bits = bits;
    for (size_t q = 0; q < num_query_tokens; ++q) {
        out.cbex[q] = out.cbex_lanes[q] = queries[q].cbex_sumq;
        out.cb1_lanes[q] = queries[q].cb1_sumq;
    }
}

void build_layout(const query_object* queries,
                  size_t num_query_tokens,
                  size_t dim,
                  size_t bits,
                  query_layout& c,
                  size_t qbits) {
    if (qbits != 8 && qbits != 16)
        throw std::invalid_argument("residual query bits must be 8 or 16");
    const bool eight = qbits == 8;
    const int64_t qmax = query_max(dim, bits, qbits);
    c.query_bits = qbits;
    c.num_query_tokens = num_query_tokens;
    c.dim = dim;
    c.bits = bits;
    c.lanes = (num_query_tokens + 15) / 16 * 16;
    c.rows.resize(num_query_tokens * dim);
    c.cbex.resize(num_query_tokens);
    c.scale.assign(c.lanes, 0.f);
    c.cbex_lanes.assign(c.lanes, 0.f);
    c.cb1_lanes.assign(c.lanes, 0.f);
    c.pairs.assign(eight ? 0 : dim / 2 * c.lanes, 0);
    const size_t groups = c.lanes / 16, chunks = dim / 64;
    c.high.assign(groups * chunks * 1024, 0);
    c.low.assign(eight ? 0 : groups * chunks * 1024, 0);
    std::vector<int16_t> q16(dim);
    for (size_t q = 0; q < num_query_tokens; ++q) {
        const float* x = queries[q].rotated_query;
        std::memcpy(c.rows.data() + q * dim, x, dim * sizeof(float));
        c.cbex[q] = c.cbex_lanes[q] = queries[q].cbex_sumq;
        c.cb1_lanes[q] = queries[q].cb1_sumq;
        float peak = 0;
        for (size_t d = 0; d < dim; ++d)
            peak = std::max(peak, std::abs(x[d]));
        const float s = peak > 0 ? peak / float(qmax) : 1.f;
        c.scale[q] = s;
        for (size_t d = 0; d < dim; ++d)
            q16[d] = int16_t(std::clamp<long>(std::lrint(x[d] / s), -qmax, qmax));
        const size_t g = q / 16, lane = q % 16;
        if (eight) {
            for (size_t d = 0; d < dim; ++d)
                c.high[(g * chunks + d / 64) * 1024 + (d % 64 / 4) * 64 + lane * 4 + d % 4] =
                    int8_t(q16[d]);
            continue;
        }
        // VNNI: lane q of pair row d / 2 = (q16_d, q16_d+1), low int16 first (vpdpwssd's a0, a1).
        for (size_t d = 0; d < dim; d += 2)
            c.pairs[d / 2 * c.lanes + q] =
                int32_t(uint16_t(q16[d]) | uint32_t(uint16_t(q16[d + 1])) << 16);
        // AMX: hi = round(q16 / 256) (the + 128 rounds, the shift floors), so lo = q16 - 256 hi is
        // in [-128, 127] and both fit int8. Byte position: chunk d / 64 of group g's tiles, row
        // d % 64 / 4, byte 4 lane + d % 4 (the B-tile VNNI layout: 4 consecutive dimensions of one
        // query token side by side).
        for (size_t d = 0; d < dim; ++d) {
            const int hi = (q16[d] + 128) >> 8, lo = q16[d] - 256 * hi;
            const size_t at = (g * chunks + d / 64) * 1024 + (d % 64 / 4) * 64 + lane * 4 + d % 4;
            c.high[at] = int8_t(hi);
            c.low[at] = int8_t(lo);
        }
    }
}
}  // namespace residual_int

namespace {
using namespace residual_int;

// Token t's codes 2^bits sign + code as int16, dimension order.
void decode(const residual_document& doc, size_t t, int16_t* out) {
    const size_t dim = doc.padded_dim;
    const uint8_t* record = doc.records + t * (dim * doc.bits / 8);
    const auto* signs = reinterpret_cast<const uint64_t*>(doc.sign_words + t * dim / 8);
    if (doc.bits == 4) {
        // ip16_fxu4: 8 bytes per 16 dimensions, low nibbles 0-7, high 8-15; 64 dimensions (32
        // bytes, four groups) per step. Per 128-bit lane the 64-bit unpacks give groups (0, 2)
        // and (1, 3) in dimension order; the lane permutes put them back in order.
        // lo, hi: each byte's low and high nibble (qword g: dimensions 0-7 and 8-15 of group g);
        // even = groups 0, 2 and odd = groups 1, 3; permute2x128 0x20 takes both low 128-bit
        // lanes (groups 0, 1), 0x31 both high lanes (groups 2, 3). cvtepu8_epi16 widens 32 bytes
        // to 32 int16; mask_add adds 16 where the sign bit is set (sign word i / 64: bits 0-31 for
        // the first 32 dimensions, 32-63 for the next).
        const __m256i fifteen = _mm256_set1_epi8(15);
        const __m512i sixteen = _mm512_set1_epi16(16);
        for (size_t i = 0; i < dim; i += 64) {
            const __m256i packed =
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(record + i / 2));
            const __m256i lo = _mm256_and_si256(packed, fifteen);
            const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), fifteen);
            const __m256i even = _mm256_unpacklo_epi64(lo, hi), odd = _mm256_unpackhi_epi64(lo, hi);
            __m512i first = _mm512_cvtepu8_epi16(_mm256_permute2x128_si256(even, odd, 0x20));
            __m512i second = _mm512_cvtepu8_epi16(_mm256_permute2x128_si256(even, odd, 0x31));
            first = _mm512_mask_add_epi16(first, __mmask32(signs[i / 64]), first, sixteen);
            second = _mm512_mask_add_epi16(second, __mmask32(signs[i / 64] >> 32), second, sixteen);
            _mm512_storeu_si512(out + i, first);
            _mm512_storeu_si512(out + i + 32, second);
        }
        return;
    }
    // 8-bit: 32 code bytes widened to int16, + 256 where the sign bit (bits i % 64 .. + 31 of
    // word i / 64) is set.
    for (size_t i = 0; i < dim; i += 32) {
        __m512i code =
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(record + i)));
        const __mmask32 sign = __mmask32(signs[i / 64] >> (i % 64));
        code = _mm512_mask_add_epi16(code, sign, code, _mm512_set1_epi16(int16_t(1 << doc.bits)));
        _mm512_storeu_si512(out + i, code);
    }
}

// Token t's 4-bit values 2^4 sign + code (0..31) as bytes, dimension order: decode_block's steps
// in residual_int8_amx.cpp, into a token-major row of dim bytes.
//   1. 128 dimensions (64 packed bytes) per step: each byte's low and high nibble (qword g of lo
//      and hi: dimensions 0-7 and 8-15 of 16-dimension group g, per 128-bit lane two groups);
//   2. unpacklo/hi_epi64 pair each group's two qwords (dimension order within the group);
//   3. permutex2var_epi64 puts the groups in order: 64 dimensions per output register;
//   4. mask_add adds 16 where the sign bit is set (sign word k: dimensions 64 k .. 64 k + 63).
// An odd last 64 dimensions take the same steps on 32 bytes.
void decode_bytes(const residual_document& doc, size_t t, uint8_t* out) {
    const size_t dim = doc.padded_dim, chunks = dim / 64;
    const uint8_t* record = doc.records + t * (dim / 2);
    const auto* signs = reinterpret_cast<const uint64_t*>(doc.sign_words + t * dim / 8);
    const __m512i fifteen = _mm512_set1_epi8(15), sixteen = _mm512_set1_epi8(16);
    // _mm512_set_epi64 lists qwords from the highest: output qwords 0-7 take (ul, uh) qwords
    // 0, 1, 8, 9, 2, 3, 10, 11 (groups 0-3) and 4, 5, 12, 13, 6, 7, 14, 15 (groups 4-7).
    const __m512i order0 = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0),
                  order1 = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
    size_t k = 0;
    for (; k + 2 <= chunks; k += 2) {
        const __m512i packed = _mm512_loadu_si512(record + 32 * k);  // 1.
        const __m512i lo = _mm512_and_si512(packed, fifteen);
        const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(packed, 4), fifteen);
        const __m512i ul = _mm512_unpacklo_epi64(lo, hi), uh = _mm512_unpackhi_epi64(lo, hi);  // 2.
        __m512i v0 = _mm512_permutex2var_epi64(ul, order0, uh),                                // 3.
            v1 = _mm512_permutex2var_epi64(ul, order1, uh);
        v0 = _mm512_mask_add_epi8(v0, __mmask64(signs[k]), v0, sixteen);  // 4.
        v1 = _mm512_mask_add_epi8(v1, __mmask64(signs[k + 1]), v1, sixteen);
        _mm512_storeu_si512(out + 64 * k, v0);
        _mm512_storeu_si512(out + 64 * (k + 1), v1);
    }
    if (k < chunks) {
        // permute2x128 0x20 takes the low lanes of ul and uh (groups 0, 1), 0x31 the high lanes
        // (groups 2, 3).
        const __m256i packed =
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(record + 32 * k));
        const __m256i lo = _mm256_and_si256(packed, _mm256_set1_epi8(15));
        const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(packed, 4), _mm256_set1_epi8(15));
        const __m256i ul = _mm256_unpacklo_epi64(lo, hi), uh = _mm256_unpackhi_epi64(lo, hi);
        __m512i v =
            _mm512_inserti64x4(_mm512_castsi256_si512(_mm256_permute2x128_si256(ul, uh, 0x20)),
                               _mm256_permute2x128_si256(ul, uh, 0x31),
                               1);
        v = _mm512_mask_add_epi8(v, __mmask64(signs[k]), v, sixteen);
        _mm512_storeu_si512(out + 64 * k, v);
    }
}

// residual_maxsim_bounds_vnni: per query group the widths (delta per lane, 0 in padding) and
// the running maxima of the ends.
struct widened {
    const float* delta = nullptr;
    __m512 lo[2], hi[2];
};

// Fold modes: plain (the MaxSim), ends (also the bounds' ends), winners (also each query lane's
// winning token; token[g] holds group g's indices, first is the tile's first token).
enum fold {
    kPlain,
    kEnds,
    kWinners
};

// Document tokens [t0, t0 + TB) (codes: their decoded rows, int16 or, for 4-bit codes, bytes)
// against G groups of 16 query lanes, all dimensions:
//   1. int16: per dimension pair p, load each group's query pairs (16 lanes: (q16_2p, q16_2p+1)
//      of one query token each), broadcast token t's code pair (c_2p, c_2p+1) to all lanes, and
//      vpdpwssd into acc[g][t];
//      bytes: per 4 dimensions c, load each group's high and low query bytes of those dimensions
//      (64 bytes each: lane q's 4 bytes at 4q), broadcast token t's 4 value bytes, and vpdpbusd
//      into hi[g][t] and lo[g][t]; acc = 256 hi + lo;
//   2. acc[g][t] lane q is then the exact int32 sum_d q16_d c_td; finish* turns it into the
//      float score (acc s_q - cbex_q) factor_t and folds it into the group's per-lane maxima
//      best[g].
template <int G, int TB, int M, class Code>
inline void tile(const query_layout& L,
                 size_t g0,
                 const Code* codes,
                 const float* factors,
                 __m512* best,
                 widened* wide = nullptr,
                 __m512i* token = nullptr,
                 int32_t first = 0) {
    const size_t dim = L.dim;
    __m512i acc[G][TB];
    if constexpr (std::is_same_v<Code, int16_t>) {
        for (int g = 0; g < G; ++g)
            for (int t = 0; t < TB; ++t)
                acc[g][t] = _mm512_setzero_si512();
        for (size_t p = 0; p < dim / 2; ++p) {  // 1.
            __m512i q[G];
            for (int g = 0; g < G; ++g)
                q[g] = _mm512_load_si512(L.pairs.data() + p * L.lanes + 16 * (g0 + g));
            for (int t = 0; t < TB; ++t) {
                int32_t pair;
                // The two int16 codes as one 32-bit word.
                std::memcpy(&pair, codes + t * dim + 2 * p, 4);
                const __m512i c = _mm512_set1_epi32(pair);
                for (int g = 0; g < G; ++g)
                    acc[g][t] = _mm512_dpwssd_epi32(acc[g][t], q[g], c);
            }
        }
    } else {
        const size_t group_bytes = dim / 64 * 1024;
        const int8_t* high = L.high.data() + g0 * group_bytes;
        const int8_t* low = L.low.data() + g0 * group_bytes;
        __m512i hi[G][TB], lo[G][TB];
        for (int g = 0; g < G; ++g)
            for (int t = 0; t < TB; ++t)
                hi[g][t] = lo[g][t] = _mm512_setzero_si512();
        for (size_t c = 0; c < dim / 4; ++c) {  // 1.
            __m512i qh[G], ql[G];
            for (int g = 0; g < G; ++g) {
                qh[g] = _mm512_load_si512(high + g * group_bytes + 64 * c);
                ql[g] = _mm512_load_si512(low + g * group_bytes + 64 * c);
            }
            for (int t = 0; t < TB; ++t) {
                int32_t four;
                std::memcpy(&four, codes + t * dim + 4 * c, 4);
                const __m512i b = _mm512_set1_epi32(four);
                for (int g = 0; g < G; ++g) {
                    hi[g][t] = _mm512_dpbusd_epi32(hi[g][t], b, qh[g]);
                    lo[g][t] = _mm512_dpbusd_epi32(lo[g][t], b, ql[g]);
                }
            }
        }
        for (int g = 0; g < G; ++g)
            for (int t = 0; t < TB; ++t)
                acc[g][t] = _mm512_add_epi32(_mm512_slli_epi32(hi[g][t], 8), lo[g][t]);
    }
    for (int g = 0; g < G; ++g) {  // 2.
        const __m512 s = _mm512_load_ps(L.scale.data() + 16 * (g0 + g));
        const __m512 cb = _mm512_load_ps(L.cbex_lanes.data() + 16 * (g0 + g));
        if constexpr (M == kPlain) {
            for (int t = 0; t < TB; ++t)
                finish(acc[g][t], s, cb, factors[t], best[g]);
        } else if constexpr (M == kWinners) {
            __m512i id = _mm512_set1_epi32(first);
            for (int t = 0; t < TB; ++t, id = _mm512_add_epi32(id, _mm512_set1_epi32(1)))
                finish_argmax(acc[g][t], s, cb, factors[t], best[g], token[g], id);
        } else {
            widened_lanes lanes{
                _mm512_load_ps(wide->delta + 16 * (g0 + g)), wide->lo[g], wide->hi[g]};
            for (int t = 0; t < TB; ++t)
                finish_widened(acc[g][t], s, cb, factors[t], best[g], &lanes);
            wide->lo[g] = lanes.lo, wide->hi[g] = lanes.hi;
        }
    }
}

template <int G, int M, class Code>
void tokens(const query_layout& L,
            size_t g0,
            const Code* codes,
            const float* factors,
            size_t count,
            __m512* best,
            widened* wide = nullptr,
            __m512i* token = nullptr) {
    // int16: 12 tokens x 2 groups = 24 accumulators, also with the winners' two index registers;
    // 8 tokens with the widened maxima. Bytes: half the tokens (high and low accumulators).
    constexpr int TB = (M == kEnds ? 8 : 12) / (std::is_same_v<Code, int16_t> ? 1 : 2);
    size_t t = 0;
    for (; t + TB <= count; t += TB)
        tile<G, TB, M>(L, g0, codes + t * L.dim, factors + t, best, wide, token, int32_t(t));
    const Code* c = codes + t * L.dim;
    const float* f = factors + t;
    auto tail = [&]<int N>() {
        if constexpr (N < TB)
            tile<G, N, M>(L, g0, c, f, best, wide, token, int32_t(t));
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

// The byte path for 4-bit codes and one query group (at most 16 query tokens). With two groups
// per tile it was faster on a Xeon Silver 4214R (one 512-bit FMA unit) but 2-3% slower end to
// end on a Xeon Gold 6526Y (two), so more query tokens keep the int16 path.
bool byte_path(const residual_document& doc, const query_layout& L) {
    return doc.bits == 4 && L.lanes == 16;
}

// A document's tokens decoded once for the tiles, per thread: byte rows (decode_bytes) when
// `bytes`, else int16 rows (decode).
struct decoded_document {
    const int16_t* words = nullptr;
    const uint8_t* bytes = nullptr;
};

decoded_document decode_document(const residual_document& doc, bool bytes) {
    const size_t dim = doc.padded_dim;
    thread_local aligned_vector_64<int16_t> words;
    thread_local aligned_vector_64<uint8_t> byte_rows;
    if (bytes) {
        byte_rows.resize(doc.count * dim);
        uint8_t* const out = byte_rows.data();
        for (size_t t = 0; t < doc.count; ++t)
            decode_bytes(doc, t, out + t * dim);
        return {nullptr, out};
    }
    words.resize(doc.count * dim);
    int16_t* const out = words.data();
    for (size_t t = 0; t < doc.count; ++t)
        decode(doc, t, out + t * dim);
    return {out, nullptr};
}

// All tokens against query groups g0 and, if `pair`, g0 + 1 (tokens), on the document's rows.
template <int M>
void fold_groups(const query_layout& L,
                 size_t g0,
                 bool pair,
                 const decoded_document& rows,
                 const float* factors,
                 size_t count,
                 __m512* best,
                 widened* wide = nullptr,
                 __m512i* token = nullptr) {
    auto run = [&](const auto* codes) {
        if (pair)
            tokens<2, M>(L, g0, codes, factors, count, best, wide, token);
        else
            tokens<1, M>(L, g0, codes, factors, count, best, wide, token);
    };
    if (rows.bytes)
        run(rows.bytes);
    else
        run(rows.words);
}
}  // namespace

bool residual_vnni_available() {
    return __builtin_cpu_supports("avx512vnni") && __builtin_cpu_supports("avx512bw");
}

float residual_maxsim_vnni(const residual_document& doc,
                           const query_object* queries,
                           size_t num_query_tokens,
                           const query_layout* prepared) {
    check_document(doc, queries, num_query_tokens);
    if (!doc.count)
        return -std::numeric_limits<float>::infinity() * float(num_query_tokens);
    const size_t dim = doc.padded_dim;
    const auto& L = layout_or(prepared, queries, num_query_tokens, dim, doc.bits, 16);
    thread_local std::vector<float> factors;
    factors.resize(doc.count);
    // Reached once, through pointers (as in refine/one_bit_amx.cpp): with -fPIC a thread_local access
    // is a __tls_get_addr call, which in a loop spills the vector registers around it.
    float* const token_factors = factors.data();
    load_scales(doc, token_factors);
    const decoded_document rows = decode_document(doc, byte_path(doc, L));
    const size_t groups = L.lanes / 16;
    float sum = 0;
    for (size_t g0 = 0; g0 < groups; g0 += 2) {
        __m512 best[2] = {_mm512_set1_ps(-std::numeric_limits<float>::infinity()),
                          _mm512_set1_ps(-std::numeric_limits<float>::infinity())};
        const bool pair = groups - g0 >= 2;
        fold_groups<kPlain>(L, g0, pair, rows, token_factors, doc.count, best);
        if (nonfinite_lanes(best[0]) | (pair ? nonfinite_lanes(best[1]) : 0))
            throw std::runtime_error("nonfinite disk residual score");
        alignas(64) float lanes[32];
        _mm512_store_ps(lanes, best[0]);
        _mm512_store_ps(lanes + 16, best[1]);
        for (size_t q = 16 * g0; q < std::min(num_query_tokens, 16 * g0 + 32); ++q)
            sum += lanes[q - 16 * g0];
    }
    return sum;
}

void residual_maxsim_bounds_vnni(const residual_document& doc,
                                 const query_object* queries,
                                 size_t num_query_tokens,
                                 const float* delta,
                                 const query_layout* prepared,
                                 float out[3]) {
    check_document(doc, queries, num_query_tokens);
    if (!doc.count) {
        out[0] = out[1] = out[2] =
            -std::numeric_limits<float>::infinity() * float(num_query_tokens);
        return;
    }
    const size_t dim = doc.padded_dim;
    const auto& L = layout_or(prepared, queries, num_query_tokens, dim, doc.bits, 16);
    thread_local std::vector<float> factors;
    thread_local aligned_vector_64<float> lanes_delta;
    factors.resize(doc.count);
    float* const token_factors = factors.data();
    lanes_delta.assign(L.lanes, 0.f);
    std::copy(delta, delta + num_query_tokens, lanes_delta.begin());
    const float* const delta_by_lane = lanes_delta.data();
    load_scales(doc, token_factors);
    const decoded_document rows = decode_document(doc, byte_path(doc, L));
    const size_t groups = L.lanes / 16;
    const __m512 none = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    // Summed as residual_maxsim_vnni sums, so the score is bit-identical to it.
    float sum[3] = {0, 0, 0};
    for (size_t g0 = 0; g0 < groups; g0 += 2) {
        __m512 best[2] = {none, none};
        widened wide{delta_by_lane, {none, none}, {none, none}};
        const bool pair = groups - g0 >= 2;
        fold_groups<kEnds>(L, g0, pair, rows, token_factors, doc.count, best, &wide);
        if (nonfinite_lanes(best[0]) | (pair ? nonfinite_lanes(best[1]) : 0))
            throw std::runtime_error("nonfinite disk residual score");
        const __m512* parts[3] = {wide.lo, best, wide.hi};
        for (int k = 0; k < 3; ++k) {
            alignas(64) float lanes[32];
            _mm512_store_ps(lanes, parts[k][0]);
            _mm512_store_ps(lanes + 16, parts[k][1]);
            for (size_t q = 16 * g0; q < std::min(num_query_tokens, 16 * g0 + 32); ++q)
                sum[k] += lanes[q - 16 * g0];
        }
    }
    for (int k = 0; k < 3; ++k)
        out[k] = sum[k];
}

float residual_maxsim_argmax_vnni(const residual_document& doc,
                                  const query_object* queries,
                                  size_t num_query_tokens,
                                  const query_layout* prepared,
                                  int32_t* winner) {
    check_document(doc, queries, num_query_tokens);
    if (!doc.count) {
        std::fill(winner, winner + num_query_tokens, -1);
        return -std::numeric_limits<float>::infinity() * float(num_query_tokens);
    }
    const size_t dim = doc.padded_dim;
    const auto& L = layout_or(prepared, queries, num_query_tokens, dim, doc.bits, 16);
    thread_local std::vector<float> factors;
    factors.resize(doc.count);
    float* const token_factors = factors.data();
    load_scales(doc, token_factors);
    const decoded_document rows = decode_document(doc, byte_path(doc, L));
    const size_t groups = L.lanes / 16;
    float sum = 0;  // summed as residual_maxsim_vnni sums: the score is bit-identical to it
    for (size_t g0 = 0; g0 < groups; g0 += 2) {
        __m512 best[2] = {_mm512_set1_ps(-std::numeric_limits<float>::infinity()),
                          _mm512_set1_ps(-std::numeric_limits<float>::infinity())};
        __m512i token[2] = {_mm512_setzero_si512(), _mm512_setzero_si512()};
        const bool pair = groups - g0 >= 2;
        fold_groups<kWinners>(L, g0, pair, rows, token_factors, doc.count, best, nullptr, token);
        if (nonfinite_lanes(best[0]) | (pair ? nonfinite_lanes(best[1]) : 0))
            throw std::runtime_error("nonfinite disk residual score");
        alignas(64) float lanes[32];
        alignas(64) int32_t index[32];
        _mm512_store_ps(lanes, best[0]);
        _mm512_store_ps(lanes + 16, best[1]);
        _mm512_store_si512(index, token[0]);
        _mm512_store_si512(index + 16, token[1]);
        for (size_t q = 16 * g0; q < std::min(num_query_tokens, 16 * g0 + 32); ++q) {
            sum += lanes[q - 16 * g0];
            winner[q] = index[q - 16 * g0];
        }
    }
    return sum;
}
}  // namespace mars::kernels
