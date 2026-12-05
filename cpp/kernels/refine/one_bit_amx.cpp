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
                         size_t num_query_tokens) {
    if (!queries || !num_query_tokens || dim % 64)
        throw std::invalid_argument("invalid 1-bit AMX refinement input");
    return one_bit_maxsim_amx(
        layout_for(queries, num_query_tokens, dim, 0), sign_words, factors, count);
}

// Document tokens are A, the query is B,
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
    const size_t num_query_tokens = L.num_query_tokens, dim = L.dim;
    if (!count)
        return -std::numeric_limits<float>::infinity() * float(num_query_tokens);
    if (!num_query_tokens || dim % 64 || L.bits != 0 || !sign_words)
        throw std::invalid_argument("invalid 1-bit AMX refinement input");
    // factors null: a constant factor (sign-only records), maxima on the integer sums, converted
    // once per query token: equal bit for bit to all factors 1, since the score grows with the sum.
    // int8 query: one product per chunk (the 4-bit kernels' q8 variants).
    const bool q8 = L.query_bits == 8;
    if (!residual_amx_available())
        throw std::runtime_error("AMX-INT8 is not available");
    const size_t chunks = dim / 64, blocks = (count + 15) / 16, words = dim / 64;
    thread_local aligned_vector_64<uint8_t> rows;
    if (rows.size() < blocks * chunks * 1024)
        rows.resize(blocks * chunks * 1024);
    // thread_local buffers are reached once, through a pointer: with -fPIC (libmars, the Python
    // module) each access is a __tls_get_addr call, which inside a loop spills the vector
    // registers around it.
    uint8_t* const tile_rows = rows.data();
    const size_t used = count - 16 * (blocks - 1);
    if (used < 16)
        for (size_t k = 0; k < chunks; ++k)
            std::memset(
                tile_rows + ((blocks - 1) * chunks + k) * 1024 + used * 64, 0, (16 - used) * 64);
    (void)words;
    const auto& dec = decoder_for(dim);
    auto decode = [&](size_t b) {
        dec.decode(reinterpret_cast<const uint8_t*>(sign_words) + 16 * b * (dim / 8),
                   std::min<size_t>(16, count - 16 * b),
                   [&](size_t t, size_t k, __m512i row) {
                       _mm512_store_si512(tile_rows + (b * chunks + k) * 1024 + t * 64, row);
                   });
    };
    // --amx-schedule (rerank/residual.hpp): decode_first and naive decode every block before any
    // tile work.
    const amx_schedule schedule = current_amx_schedule();
    if (schedule != amx_schedule::kOptimized)
        for (size_t b = 0; b < blocks; ++b)
            decode(b);
    auto decode_once = [&](size_t b) {
        if (schedule == amx_schedule::kOptimized)
            decode(b);
    };
    // The block kernels read 4-bit-style rows: describe the buffer as such.
    const residual_document shape{count, dim, 4, nullptr, nullptr};
    const amx_document d{&shape, dim, chunks, blocks, tile_rows, nullptr};
    thread_local bool configured = false;
    if (!configured) {
        configure();
        configured = true;
    }
    alignas(64) int32_t acc[4][16][16];
    float sum = 0;
    __mmask16 bad = 0;
    // naive: one block per tile product, every score stored, then MaxSim.
    if (schedule == amx_schedule::kNaive) {
        thread_local aligned_vector_64<float> matrix;      // [token][16 query lanes], with factors
        thread_local aligned_vector_64<int32_t> integers;  // the integer sums, constant factor
        if (factors && matrix.size() < blocks * 256)
            matrix.resize(blocks * 256);
        if (!factors && integers.size() < blocks * 256)
            integers.resize(blocks * 256);
        float* const token_scores = matrix.data();
        int32_t* const token_sums = integers.data();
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
                            acc, n, factors + 16 * b, s, cb, token_scores + 256 * b);
                    else
                        epilogue_store<false>(
                            acc, n, factors + 16 * b, s, cb, token_scores + 256 * b);
                } else
                    for (size_t r = 0; r < n; ++r)
                        _mm512_store_si512(
                            token_sums + 256 * b + 16 * r,
                            q8 ? _mm512_load_si512(acc[0][r])
                               : _mm512_add_epi32(
                                     _mm512_slli_epi32(_mm512_load_si512(acc[0][r]), 8),
                                     _mm512_load_si512(acc[1][r])));
            }
            __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
            if (factors)
                for (size_t r = 0; r < count; ++r)
                    best = _mm512_max_ps(best, _mm512_load_ps(token_scores + 16 * r));
            else {
                __m512i top = _mm512_set1_epi32(std::numeric_limits<int32_t>::min());
                for (size_t r = 0; r < count; ++r)
                    top = _mm512_max_epi32(top, _mm512_load_si512(token_sums + 16 * r));
                best = _mm512_fmsub_ps(_mm512_cvtepi32_ps(top), s, cb);
            }
            bad |= nonfinite_lanes(best);
            alignas(64) float lanes[16];
            _mm512_store_ps(lanes, best);
            for (size_t q = 16 * g; q < std::min(num_query_tokens, 16 * g + 16); ++q)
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
        for (size_t q = 16 * g; q < std::min(num_query_tokens, 16 * g + 16); ++q)
            sum += lanes[q - 16 * g];
    }
    if (bad)
        throw std::runtime_error("nonfinite 1-bit refinement score");
    return sum;
}
}  // namespace mars::kernels
