// See one_bit_amx.hpp. Compiled with -mamx-tile -mamx-int8.
//
// AMX-INT8 in brief. Eight tile registers, each up to 16 rows x 64 bytes; _tile_loadconfig sets
// every tile's shape for the thread (here all 16 x 64). _tile_loadd(t, p, stride) fills tile t
// row by row, row r from the 64 bytes at p + r * stride; _tile_stored writes a tile back the
// same way; _tile_zero clears one. A dot-product instruction _tile_dp*(C, A, B) multiplies a
// 16 x 64 byte matrix A by a 64 x 16 byte matrix B into the 16 x 16 int32 matrix C (16 rows x 64
// bytes):
//   C[m][n] += sum_{r < 16, i < 4} A[m][4r + i] * B[r][4n + i]
// B is stored in the VNNI layout: tile row r holds logical rows 4r .. 4r + 3 of B, the four
// bytes of column n side by side at bytes 4n .. 4n + 3. The two letters after "dp" give the
// signedness of A and B: dpbsud = A signed, B unsigned; dpbusd = A unsigned, B signed. Each
// kernel below splits the dimensions into 64-dimension chunks (one product per chunk, sums
// accumulated in C) and puts 16 query tokens on one side and 16 document tokens on the other.
#include "kernels/refine/one_bit_amx.hpp"
#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>
#include "core/query.hpp"
#include "kernels/rerank/residual.hpp"
#include "kernels/rerank/residual_int8_amx_tiles.hpp"

namespace mars::kernels::fastscan_amx {
namespace {
// _tile_loadconfig's 64-byte operand: palette 1 (8 tiles of up to 16 x 64 bytes), then per tile
// t its bytes per row colsb[t] and its rows rows[t]; tiles left at 0 are unused.
struct alignas(64) tile_config {
    uint8_t palette = 1, start_row = 0, reserved[14] = {};
    uint16_t colsb[16] = {};
    uint8_t rows[16] = {};
};

// Tiles 0-7 all 16 x 64 bytes, once per thread. for_each_tile_bits uses 0-1 (accumulators C:
// query high and low bytes), 2-3 (A: query high and low bytes of one chunk) and 6 (B: token bits
// of one chunk); 4, 5 and 7 are unused.
void configure() {
    thread_local bool done = false;
    if (done)
        return;
    tile_config c;
    for (int i = 0; i < 8; ++i) {
        c.rows[i] = 16;
        c.colsb[i] = 64;
    }
    _tile_loadconfig(&c);
    done = true;
}

// Byte j of a codebook's 16 packed bytes holds lane (j % 2) * 8 + j / 2 in its
// low nibble (and that lane + 16 in its high nibble): lane n is at byte
// 2 (n % 8) + n / 8.
const __m512i& lane_bytes() {
    static const __m512i v =
        _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    return v;
}

// Nibble x -> 4 bytes (bit i of x as byte i), one dword per nibble value.
const __m512i& nibble_bytes() {
    static const __m512i v = [] {
        alignas(64) uint32_t t[16];
        for (uint32_t x = 0; x < 16; ++x)
            t[x] = (x & 1) | ((x >> 1 & 1) << 8) | ((x >> 2 & 1) << 16) | ((x >> 3 & 1) << 24);
        return _mm512_load_si512(t);
    }();
    return v;
}

// Token rows of 16 tokens (half h of a 32-token block) for 64-dimension chunk k: row r is
// codebook 16 k + r, 4 bytes per token. lanes and table are lane_bytes() and nibble_bytes(),
// loaded once by the caller and kept in registers, since the function-local statics' guards and
// loads are costly in this loop. The rows form one B tile (VNNI layout, 64 dimensions x 16
// tokens): row r, bytes 4n .. 4n + 3 = token n's bits of dimensions 64 k + 4 r .. + 3 as 0/1
// bytes.
inline void build_rows(
    const uint8_t* block, size_t h, size_t k, uint8_t* rows, __m512i lanes, __m512i table) {
    const __m512i shift = _mm512_set1_epi32(int(4 * h)), fifteen = _mm512_set1_epi32(15);
    for (size_t r = 0; r < 16; ++r) {
        const size_t c = 16 * k + r;  // codebook: dimensions 4c .. 4c + 3
        // pack_codes: per 8 dimensions 32 bytes, codebook 2i's 16 bytes then codebook 2i + 1's.
        const auto* bytes = block + (c / 2) * 32 + (c % 2) * 16;
        // The 16 bytes widened to 16 dwords (byte j in dword j); permutexvar(lanes, .) sets dword
        // n to dword lanes[n], token n's byte; the variable shift (0 or 4) and the mask keep half
        // h's nibble.
        const __m512i packed =
            _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(bytes)));
        const __m512i nibble = _mm512_and_si512(
            _mm512_srlv_epi32(_mm512_permutexvar_epi32(lanes, packed), shift), fifteen);
        // Table lookup by permute: dword n takes table dword nibble[n], 4 bits as 0/1 bytes.
        _mm512_store_si512(rows + 64 * r, _mm512_permutexvar_epi32(nibble, table));
    }
}

// The same rows from token-major sign codes (stride bytes per token, bit j of byte i = dimension
// 8i + j), tokens first .. first + 15 of which `valid` exist: codebook c's nibble of a token is
// bits 4 (c % 16) .. 4 (c % 16) + 3 of its 64-bit word c / 16. Missing tokens read as zero, so
// nothing past the record is read.
inline void build_rows_signs(const uint8_t* codes,
                             size_t stride,
                             size_t first,
                             size_t valid,
                             size_t k,
                             uint8_t* rows,
                             __m512i table) {
    const __m512i index = _mm512_setr_epi64(0, 1, 2, 3, 4, 5, 6, 7);
    const __m512i step = _mm512_set1_epi64(int64_t(stride));
    const __m512i at_lo = _mm512_mullo_epi64(index, step),
                  at_hi = _mm512_add_epi64(at_lo, _mm512_slli_epi64(step, 3));
    const auto* base = reinterpret_cast<const long long*>(codes + first * stride + 8 * k);
    const __mmask8 m_lo = __mmask8(valid >= 8 ? 0xff : (1u << valid) - 1);
    const __mmask8 m_hi = __mmask8(valid >= 16 ? 0xff : valid > 8 ? (1u << (valid - 8)) - 1 : 0);
    const __m512i zero = _mm512_setzero_si512();
    // Two 8-lane gathers of 64-bit words: lane j reads the 8 bytes at base + at[j] (scale 1: byte
    // offsets), word k (dimensions 64 k .. 64 k + 63) of token first + j (lo) and first + 8 + j
    // (hi); lanes of missing tokens read 0.
    const __m512i lo = _mm512_mask_i64gather_epi64(zero, m_lo, at_lo, base, 1);
    const __m512i hi = _mm512_mask_i64gather_epi64(zero, m_hi, at_hi, base, 1);
    const __m512i fifteen = _mm512_set1_epi64(15);
    for (size_t r = 0; r < 16; ++r) {
        // Row r: nibble r of every word, narrowed from 64-bit lanes to dwords (tokens 0-7, then
        // 8-15), then the nibble table as in build_rows.
        const __m512i a = _mm512_and_si512(_mm512_srli_epi64(lo, unsigned(4 * r)), fifteen);
        const __m512i b = _mm512_and_si512(_mm512_srli_epi64(hi, unsigned(4 * r)), fifteen);
        const __m512i nibble = _mm512_inserti64x4(
            _mm512_castsi256_si512(_mm512_cvtepi64_epi32(a)), _mm512_cvtepi64_epi32(b), 1);
        _mm512_store_si512(rows + 64 * r, _mm512_permutexvar_epi32(nibble, table));
    }
}

// Validates the query tiles (dim a multiple of 64) and the CPU.
void check(const queries& q, const uint8_t* blocks) {
    if (!q.nq || q.dim % 64 || !blocks)
        throw std::invalid_argument("invalid FastScan AMX input");
    if (!residual_amx_available())
        throw std::runtime_error("AMX-INT8 is not available");
}

// Calls visit(q, total, s, cb, first, valid) for every 16-token group and query group: total
// holds query q's integer sums for the group's 16 tokens, whose score is
// (total * s - cb) * factor. Eight: int8 query (bits 8), one product per chunk. Signs: `blocks`
// holds token-major sign codes (flat records of block 8) instead of FastScan blocks.
// Logically, per query group g (query tokens 16 g .. 16 g + 15) and 16 document tokens, the
// 16 x dim query matrix times the dim x 16 token-bit matrix. Physically, per 64-dimension chunk
// k, one _tile_dpbsud (A signed, B unsigned):
//   A (tile 2; tile 3 for the low bytes) = 16 query tokens x 64 dimensions, the high or low
//     bytes of q16 (prepare's [group][chunk][16 rows][64 bytes], built once per query);
//   B (tile 6) = rows[k], 64 dimensions x 16 tokens in the VNNI layout (build_rows or
//     build_rows_signs);
//   C (tile 0; tile 1 for the low bytes) += A x B: [query row][token] int32 sums over the chunks.
// Per 16 document tokens:
//   1. build B for every chunk, once, reused by all query groups;
//   2. per query group: zero C, one product per chunk (two for the int16 query);
//   3. store C; per query row, total = high * 256 + low (int16) = sum_d b_td q16_qd for the 16
//      tokens, to visit.
template <bool Eight, bool Signs, class Visit>
void for_each_tile_bits(const queries& q, const uint8_t* blocks, size_t count, Visit&& visit) {
    configure();
    const size_t chunks = q.dim / 64, stride = q.dim / 8, block_bytes = 32 * stride;
    alignas(64) uint8_t rows[8][1024];  // up to 8 chunks (dim 512)
    if (chunks > 8)
        throw std::invalid_argument("FastScan AMX supports dim <= 512");
    alignas(64) int32_t acc[2][16][16];  // C stored: [high, low][query row][token]
    const __m512i lanes = lane_bytes(), table = nibble_bytes();
    for (size_t first = 0; first < count; first += 16) {
        const size_t valid = std::min<size_t>(16, count - first);
        // 1. In FastScan blocks, tokens first .. first + 15 are half (first / 16) % 2 of block
        //    first / 32.
        if constexpr (Signs) {
            for (size_t k = 0; k < chunks; ++k)
                build_rows_signs(blocks, stride, first, valid, k, rows[k], table);
        } else {
            const uint8_t* block = blocks + (first / 32) * block_bytes;
            for (size_t k = 0; k < chunks; ++k)
                build_rows(block, (first / 16) % 2, k, rows[k], lanes, table);
        }
        for (size_t g = 0; g < q.groups; ++g) {
            // 2.
            _tile_zero(0);
            _tile_zero(1);
            for (size_t k = 0; k < chunks; ++k) {
                _tile_loadd(6, rows[k], 64);
                _tile_loadd(2, q.high.data() + (g * chunks + k) * 1024, 64);
                _tile_dpbsud(0, 2, 6);
                if constexpr (!Eight) {
                    _tile_loadd(3, q.low.data() + (g * chunks + k) * 1024, 64);
                    _tile_dpbsud(1, 3, 6);
                }
            }
            // 3. (rows past nq are padding queries)
            _tile_stored(0, acc[0], 64);
            if constexpr (!Eight)
                _tile_stored(1, acc[1], 64);
            for (size_t r = 0; r < 16 && 16 * g + r < q.nq; ++r) {
                const __m512i total =
                    Eight ? _mm512_load_si512(acc[0][r])
                          : _mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(acc[0][r]), 8),
                                             _mm512_load_si512(acc[1][r]));
                visit(16 * g + r, total, q.scale[16 * g + r], q.cb1[16 * g + r], first, valid);
            }
        }
    }
}

template <bool Signs = false, class Visit>
void for_each_tile(const queries& q, const uint8_t* blocks, size_t count, Visit&& visit) {
    if (q.bits == 8)
        for_each_tile_bits<true, Signs>(q, blocks, count, visit);
    else
        for_each_tile_bits<false, Signs>(q, blocks, count, visit);
}

// The scores of 16 tokens, (total * s - cb) * factor, with the factors of the valid lanes only
// (maskz load: lanes past `valid` are 0, not loaded).
inline __m512 token_scores(__m512i total, float s, float cb, const float* factors, size_t valid) {
    const __m512 f = _mm512_maskz_loadu_ps(__mmask16((1u << valid) - 1), factors);
    return _mm512_mul_ps(
        _mm512_fmsub_ps(_mm512_cvtepi32_ps(total), _mm512_set1_ps(s), _mm512_set1_ps(cb)), f);
}
}  // namespace

void prepare(const query_object* tokens, size_t nq, size_t dim, queries& out, size_t bits) {
    if (!tokens || !nq || dim % 64)
        throw std::invalid_argument("invalid FastScan AMX queries");
    if (bits != 8 && bits != 16)
        throw std::invalid_argument("FastScan AMX query bits must be 8 or 16");
    // As residual_int::build_layout with bits = 0: codes are 0/1, so any
    // qmax <= 32639 keeps every sum in int32.
    const int64_t qmax =
        bits == 8 ? 127 : std::min<int64_t>(32639, ((int64_t(1) << 31) - 1) / int64_t(dim) - 128);
    out.bits = bits;
    out.nq = nq;
    out.dim = dim;
    out.groups = (nq + 15) / 16;
    const size_t chunks = dim / 64;
    out.high.assign(out.groups * chunks * 1024, 0);
    out.low.assign(bits == 8 ? 0 : out.groups * chunks * 1024, 0);
    out.scale.assign(out.groups * 16, 0.f);
    out.cb1.assign(out.groups * 16, 0.f);
    for (size_t q = 0; q < nq; ++q) {
        const float* x = tokens[q].rotated_query;
        float peak = 0;
        for (size_t d = 0; d < dim; ++d)
            peak = std::max(peak, std::abs(x[d]));
        const float s = peak > 0 ? peak / float(qmax) : 1.f;
        out.scale[q] = s;
        out.cb1[q] = tokens[q].cb1_sumq;
        // The A tile layout: query q is row q % 16 of group q / 16; dimension d is column d % 64
        // of chunk d / 64. int16: q16 = 256 hi + lo with lo in [-128, 127]; |q16| <= 32639 keeps
        // hi in int8.
        const size_t g = q / 16, row = q % 16;
        for (size_t d = 0; d < dim; ++d) {
            const long q16 = std::clamp<long>(std::lrint(x[d] / s), -qmax, qmax);
            const size_t at = (g * chunks + d / 64) * 1024 + row * 64 + d % 64;
            if (bits == 8) {
                out.high[at] = int8_t(q16);
                continue;
            }
            const long hi = (q16 + 128) >> 8, lo = q16 - 256 * hi;
            out.high[at] = int8_t(hi);
            out.low[at] = int8_t(lo);
        }
    }
}

void select(const queries& all, const size_t* ids, size_t n, queries& out) {
    const size_t chunks = all.dim / 64;
    out.nq = n;
    out.dim = all.dim;
    out.bits = all.bits;
    out.groups = (n + 15) / 16;
    out.high.assign(out.groups * chunks * 1024, 0);
    out.low.assign(all.bits == 8 ? 0 : out.groups * chunks * 1024, 0);
    out.scale.assign(out.groups * 16, 0.f);
    out.cb1.assign(out.groups * 16, 0.f);
    for (size_t i = 0; i < n; ++i) {
        const size_t from = ids[i];
        if (from >= all.nq)
            throw std::invalid_argument("FastScan AMX query selection");
        out.scale[i] = all.scale[from];
        out.cb1[i] = all.cb1[from];
        for (size_t k = 0; k < chunks; ++k) {
            const size_t src = ((from / 16) * chunks + k) * 1024 + (from % 16) * 64;
            const size_t dst = ((i / 16) * chunks + k) * 1024 + (i % 16) * 64;
            std::memcpy(out.high.data() + dst, all.high.data() + src, 64);
            if (all.bits != 8)
                std::memcpy(out.low.data() + dst, all.low.data() + src, 64);
        }
    }
}

void score(const queries& q,
           const uint8_t* blocks,
           size_t count,
           const float* factors,
           float* scores,
           size_t stride) {
    if (!count)
        return;
    check(q, blocks);
    if (!factors)
        throw std::invalid_argument("FastScan AMX scores need the factors");
    for_each_tile(q,
                  blocks,
                  count,
                  [&](size_t query, __m512i total, float s, float cb, size_t first, size_t valid) {
                      _mm512_mask_storeu_ps(scores + query * stride + first,
                                            __mmask16((1u << valid) - 1),
                                            token_scores(total, s, cb, factors + first, valid));
                  });
}

namespace {
template <bool Signs>
float maxsim_of(const queries& q, const uint8_t* blocks, size_t count, const float* factors) {
    if (!count)
        return -std::numeric_limits<float>::infinity() * float(q.nq);
    check(q, blocks);
    // Per query token, 16 running maxima, lane i over tokens i, 16 + i, 32 + i, ..: a masked max
    // per visit (lanes past `valid` keep theirs), then one reduce_max over the 16 lanes.
    if (!factors) {
        // Constant factor (1): total * s - cb increases with total (s > 0), so each query token's
        // maximum is that of its largest integer sum, converted once; equal bit for bit to the
        // path with all factors 1.
        thread_local aligned_vector_64<int32_t> top;  // [query][16 token lanes]
        top.assign(q.nq * 16, std::numeric_limits<int32_t>::min());
        for_each_tile<Signs>(
            q, blocks, count, [&](size_t query, __m512i total, float, float, size_t, size_t valid) {
                int32_t* b = top.data() + 16 * query;
                const __m512i t = _mm512_load_si512(b);
                _mm512_store_si512(
                    b, _mm512_mask_max_epi32(t, __mmask16((1u << valid) - 1), t, total));
            });
        float sum = 0;
        for (size_t query = 0; query < q.nq; ++query) {
            const float t =
                float(_mm512_reduce_max_epi32(_mm512_load_si512(top.data() + 16 * query)));
            const float v = std::fma(t, q.scale[query], -q.cb1[query]);
            if (!std::isfinite(v))
                throw std::runtime_error("nonfinite 1-bit refinement score");
            sum += v;
        }
        return sum;
    }
    thread_local aligned_vector_64<float> best;  // [query][16 token lanes]
    best.assign(q.nq * 16, -std::numeric_limits<float>::infinity());
    __mmask16 bad = 0;
    for_each_tile<Signs>(
        q,
        blocks,
        count,
        [&](size_t query, __m512i total, float s, float cb, size_t first, size_t valid) {
            const __mmask16 lanes = __mmask16((1u << valid) - 1);
            const __m512 v = token_scores(total, s, cb, factors + first, valid);
            bad |= _mm512_mask_fpclass_ps_mask(lanes, v, 0x99);  // NaN or infinite
            float* b = best.data() + 16 * query;
            _mm512_store_ps(b, _mm512_mask_max_ps(_mm512_load_ps(b), lanes, _mm512_load_ps(b), v));
        });
    if (bad)
        throw std::runtime_error("nonfinite 1-bit refinement score");
    float sum = 0;
    for (size_t query = 0; query < q.nq; ++query)
        sum += _mm512_reduce_max_ps(_mm512_load_ps(best.data() + 16 * query));
    return sum;
}
}  // namespace

float maxsim(const queries& q, const uint8_t* blocks, size_t count, const float* factors) {
    return maxsim_of<false>(q, blocks, count, factors);
}

float maxsim_signs(const queries& q, const uint8_t* codes, size_t count, const float* factors) {
    return maxsim_of<true>(q, codes, count, factors);
}
}  // namespace mars::kernels::fastscan_amx

namespace mars::kernels {
using namespace residual_int;
using namespace amx_tiles;

namespace {
// Token-major sign codes (stride = dim / 8 bytes per token) as AMX rows of 0/1 bytes, one 64-byte
// row per token and 64-dimension chunk. One masked 64-byte load covers 64 / stride tokens, never
// past the last one; each row is a byte permute (byte i of the row takes the code byte holding
// dimension i), an AND with the bit of i, and a min with 1. This beats a 64-bit mask move per
// row.
struct sign_decoder {
    size_t stride = 0, chunks = 0, per_load = 0;
    __m512i index[8][8];  // [token in load][chunk]
    __m512i bits, one;

    explicit sign_decoder(size_t dim)
        : stride(dim / 8), chunks(dim / 64), per_load(64 / (dim / 8)) {
        alignas(64) uint8_t t[64];
        for (size_t j = 0; j < per_load; ++j)
            for (size_t k = 0; k < chunks; ++k) {
                for (size_t b = 0; b < 64; ++b)
                    t[b] = uint8_t(stride * j + 8 * k + b / 8);
                index[j][k] = _mm512_load_si512(t);
            }
        for (size_t b = 0; b < 64; ++b)
            t[b] = uint8_t(1u << (b % 8));
        bits = _mm512_load_si512(t);
        one = _mm512_set1_epi8(1);
    }

    // store(token, chunk, row) for tokens [0, count) of `codes`. index[j][k] byte i is
    // stride * j + 8 k + i / 8, the loaded byte holding dimension 64 k + i of token j of the
    // load; bits byte i is 1 << (i % 8), that dimension's bit (permutexvar_epi8(index, x): byte
    // i takes x[index[i]]).
    template <class Store>
    void decode(const uint8_t* codes, size_t count, Store&& store) const {
        for (size_t t = 0; t < count; t += per_load) {
            // Masked byte load: only the `take` tokens' bytes are read; the rest of x is 0.
            const size_t take = std::min(per_load, count - t), bytes = take * stride;
            const __mmask64 m = bytes >= 64 ? ~__mmask64(0) : (__mmask64(1) << bytes) - 1;
            const __m512i x = _mm512_maskz_loadu_epi8(m, codes + t * stride);
            for (size_t j = 0; j < take; ++j)
                for (size_t k = 0; k < chunks; ++k)
                    store(
                        t + j,
                        k,
                        _mm512_min_epu8(
                            _mm512_and_si512(_mm512_permutexvar_epi8(index[j][k], x), bits), one));
        }
    }
};

// The calling thread's decoder for dim, rebuilt when dim changes.
const sign_decoder& decoder_for(size_t dim) {
    thread_local std::unique_ptr<sign_decoder> d;
    if (!d || d->chunks != dim / 64)
        d = std::make_unique<sign_decoder>(dim);
    return *d;
}
}  // namespace

// The sign-word refinement: the tokens' sign bits as 0/1 bytes against the int16 query tiles,
// through the rerank's 4-bit block kernels (rerank/residual_int8_amx_tiles.hpp) with values 0/1
// instead of 0..31.
float one_bit_maxsim_amx(const uint64_t* sign_words,
                         const float* factors,
                         size_t count,
                         size_t dim,
                         const query_object* queries,
                         size_t nq) {
    if (!queries || !nq || dim % 64)
        throw std::invalid_argument("invalid 1-bit AMX refinement input");
    return one_bit_maxsim_amx(layout_for(queries, nq, dim, 0), sign_words, factors, count);
}

// Here the operands swap sides relative to fastscan_amx: document tokens are A, the query is B,
// C[token][query], with _tile_dpbusd (A unsigned, B signed); tiles as amx_tiles::configure, all
// 16 x 64 bytes. Per 64-dimension chunk k:
//   A (tile 4; 5 for the next block) = 16 document tokens x 64 dimensions as 0/1 bytes, one row
//     per token: `rows`, [block][chunk][16 rows][64 bytes], decoded per document
//     (sign_decoder; the last block's padding rows zero);
//   B (tile 6; 7 for the low bytes) = query group g's bytes in the VNNI layout, row r bytes
//     4n .. 4n + 3 = dimensions 64 k + 4 r .. + 3 of query 16 g + n (query_layout::high and
//     low, built once per query);
//   C (tiles 0, 1 = high, low of block b; 2, 3 of block b + 1) = 16 tokens x 16 query lanes,
//     int32 (q8: tiles 0 and 2).
// Per query group g:
//   1. per pair of 16-token blocks: decode them (optimized schedule: while g == 0, kept for
//      later groups), then blocks4_pair: C = sum over the chunks of A x B, each B tile load
//      serving both blocks;
//   2. store C and fold its rows (tokens) into 16 per-query maxima (`fold`: scores via the
//      epilogue, or integer sums);
//   3. an odd last block alone (blocks4_single);
//   4. add the group's real query lanes to the sum, in query order.
float one_bit_maxsim_amx(const query_layout& L,
                         const uint64_t* sign_words,
                         const float* factors,
                         size_t count) {
    const size_t nq = L.nq, dim = L.dim;
    if (!count)
        return -std::numeric_limits<float>::infinity() * float(nq);
    if (!nq || dim % 64 || L.bits != 0 || !sign_words)
        throw std::invalid_argument("invalid 1-bit AMX refinement input");
    // factors null: a constant factor, maxima on the integer sums (see fastscan_amx::maxsim_of)
    // int8 query: one product per chunk (the 4-bit kernels' q8 variants).
    const bool q8 = L.qbits == 8;
    if (!residual_amx_available())
        throw std::runtime_error("AMX-INT8 is not available");
    const size_t chunks = dim / 64, blocks = (count + 15) / 16, words = dim / 64;
    thread_local aligned_vector_64<uint8_t> rows;
    if (rows.size() < blocks * chunks * 1024)
        rows.resize(blocks * chunks * 1024);
    const size_t used = count - 16 * (blocks - 1);
    if (used < 16)
        for (size_t k = 0; k < chunks; ++k)
            std::memset(
                rows.data() + ((blocks - 1) * chunks + k) * 1024 + used * 64, 0, (16 - used) * 64);
    (void)words;
    const auto& dec = decoder_for(dim);
    auto decode = [&](size_t b) {
        dec.decode(reinterpret_cast<const uint8_t*>(sign_words) + 16 * b * (dim / 8),
                   std::min<size_t>(16, count - 16 * b),
                   [&](size_t t, size_t k, __m512i row) {
                       _mm512_store_si512(rows.data() + (b * chunks + k) * 1024 + t * 64, row);
                   });
    };
    // --amx-schedule (rerank/residual.hpp): decode_first and naive decode every block before any
    // tile work.
    const amx_schedule schedule = current_amx_schedule();
    if (schedule != amx_schedule::optimized)
        for (size_t b = 0; b < blocks; ++b)
            decode(b);
    auto decode_once = [&](size_t b) {
        if (schedule == amx_schedule::optimized)
            decode(b);
    };
    // The block kernels read 4-bit-style rows: describe the buffer as such.
    const residual_document shape{count, dim, 4, nullptr, nullptr};
    const amx_document d{&shape, dim, chunks, blocks, rows.data(), nullptr};
    thread_local bool configured = false;
    if (!configured) {
        configure();
        configured = true;
    }
    alignas(64) int32_t acc[4][16][16];
    float sum = 0;
    __mmask16 bad = 0;
    // naive: one block per tile product, every score stored, then MaxSim.
    if (schedule == amx_schedule::naive) {
        thread_local aligned_vector_64<float> matrix;      // [token][16 query lanes], with factors
        thread_local aligned_vector_64<int32_t> integers;  // the integer sums, constant factor
        if (factors && matrix.size() < blocks * 256)
            matrix.resize(blocks * 256);
        if (!factors && integers.size() < blocks * 256)
            integers.resize(blocks * 256);
        for (size_t g = 0; g < L.lanes / 16; ++g) {
            const __m512 s = _mm512_load_ps(L.scale.data() + 16 * g),
                         cb = _mm512_load_ps(L.cb1_lanes.data() + 16 * g);
            const int8_t* high = L.high.data() + g * chunks * 1024;
            const int8_t* low = q8 ? nullptr : L.low.data() + g * chunks * 1024;
            for (size_t b = 0; b < blocks; ++b) {
                const size_t n = std::min<size_t>(16, count - 16 * b);
                if (q8) {
                    blocks4_single_q8(d, b, high);
                    _tile_stored(0, acc[0], 64);
                } else {
                    blocks4_single(d, b, high, low);
                    _tile_stored(0, acc[0], 64);
                    _tile_stored(1, acc[1], 64);
                }
                if (factors) {
                    if (q8)
                        epilogue_store<false, true>(
                            acc, n, factors + 16 * b, s, cb, matrix.data() + 256 * b);
                    else
                        epilogue_store<false>(
                            acc, n, factors + 16 * b, s, cb, matrix.data() + 256 * b);
                } else
                    for (size_t r = 0; r < n; ++r)
                        _mm512_store_si512(
                            integers.data() + 256 * b + 16 * r,
                            q8 ? _mm512_load_si512(acc[0][r])
                               : _mm512_add_epi32(
                                     _mm512_slli_epi32(_mm512_load_si512(acc[0][r]), 8),
                                     _mm512_load_si512(acc[1][r])));
            }
            __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
            if (factors)
                for (size_t r = 0; r < count; ++r)
                    best = _mm512_max_ps(best, _mm512_load_ps(matrix.data() + 16 * r));
            else {
                __m512i top = _mm512_set1_epi32(std::numeric_limits<int32_t>::min());
                for (size_t r = 0; r < count; ++r)
                    top = _mm512_max_epi32(top, _mm512_load_si512(integers.data() + 16 * r));
                best = _mm512_fmsub_ps(_mm512_cvtepi32_ps(top), s, cb);
            }
            bad |= nonfinite_lanes(best);
            alignas(64) float lanes[16];
            _mm512_store_ps(lanes, best);
            for (size_t q = 16 * g; q < std::min(nq, 16 * g + 16); ++q)
                sum += lanes[q - 16 * g];
        }
        if (bad)
            throw std::runtime_error("nonfinite 1-bit refinement score");
        return sum;
    }
    for (size_t g = 0; g < L.lanes / 16; ++g) {
        const __m512 s = _mm512_load_ps(L.scale.data() + 16 * g),
                     cb = _mm512_load_ps(L.cb1_lanes.data() + 16 * g);
        const int8_t* high = L.high.data() + g * chunks * 1024;
        const int8_t* low = q8 ? nullptr : L.low.data() + g * chunks * 1024;
        __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
        __m512i top = _mm512_set1_epi32(std::numeric_limits<int32_t>::min());
        // A block's rows into the maxima: scored (factors) or the integer sums (constant factor).
        auto fold = [&](const int32_t(*a)[16][16], size_t rows, size_t first) {
            if (factors) {
                if (q8)
                    epilogue<false, true>(a, rows, factors + first, s, cb, best);
                else
                    epilogue<false>(a, rows, factors + first, s, cb, best);
                return;
            }
            for (size_t r = 0; r < rows; ++r)
                top = _mm512_max_epi32(
                    top,
                    q8 ? _mm512_load_si512(a[0][r])
                       : _mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(a[0][r]), 8),
                                          _mm512_load_si512(a[1][r])));
        };
        size_t b = 0;
        for (; b + 2 <= blocks; b += 2) {  // 1. and 2.
            if (g == 0) {
                decode_once(b);
                decode_once(b + 1);
            }
            const size_t second = std::min<size_t>(16, count - 16 * (b + 1));
            if (q8) {
                blocks4_pair_q8(d, b, high);
                _tile_stored(0, acc[0], 64);
                _tile_stored(2, acc[2], 64);
                fold(acc, 16, 16 * b);
                fold(acc + 2, second, 16 * (b + 1));
                continue;
            }
            blocks4_pair(d, b, high, low);
            _tile_stored(0, acc[0], 64);
            _tile_stored(1, acc[1], 64);
            _tile_stored(2, acc[2], 64);
            _tile_stored(3, acc[3], 64);
            fold(acc, 16, 16 * b);
            fold(acc + 2, second, 16 * (b + 1));
        }
        if (b < blocks) {  // 3.
            if (g == 0)
                decode_once(b);
            if (q8) {
                blocks4_single_q8(d, b, high);
                _tile_stored(0, acc[0], 64);
                fold(acc, count - 16 * b, 16 * b);
            } else {
                blocks4_single(d, b, high, low);
                _tile_stored(0, acc[0], 64);
                _tile_stored(1, acc[1], 64);
                fold(acc, count - 16 * b, 16 * b);
            }
        }
        // 4. (constant factor: the integer maxima converted once, top * s - cb per lane)
        if (!factors)
            best = _mm512_fmsub_ps(_mm512_cvtepi32_ps(top), s, cb);
        bad |= nonfinite_lanes(best);
        alignas(64) float lanes[16];
        _mm512_store_ps(lanes, best);
        for (size_t q = 16 * g; q < std::min(nq, 16 * g + 16); ++q)
            sum += lanes[q - 16 * g];
    }
    if (bad)
        throw std::runtime_error("nonfinite 1-bit refinement score");
    return sum;
}
}  // namespace mars::kernels
