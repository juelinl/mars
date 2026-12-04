#pragma once
// Kernels for reranking from the residual tier: pure compute over one document's records, no
// I/O.
#include <cstddef>
#include <cstdint>
#include <string>

namespace mars {
struct query_object;
}

namespace mars::kernels {
namespace residual_int {
struct query_layout;
}

// One document's residual records. `records` holds `count` tokens of
// padded_dim * bits / 8 code bytes, then `count` float scales. Codes: 4-bit
// in the ip16_fxu4 nibble layout (8 bytes per 16 dimensions: low nibbles are
// dimensions 0-7, high nibbles 8-15), 8-bit one byte per dimension.
// `sign_words`: count * padded_dim / 8 bytes, the resident sign bits in
// original token order (bit d % 64 of word d / 64).
struct residual_document {
    size_t count = 0, padded_dim = 0, bits = 4;
    const uint8_t* records = nullptr;
    const uint8_t* sign_words = nullptr;
};

// Bytes per token: codes plus one float scale.
inline size_t residual_record_bytes(size_t padded_dim, size_t bits) {
    return padded_dim * bits / 8 + sizeof(float);
}

// MaxSim: sum over query tokens q of max over document tokens t of
// (sum_d q_d (2^bits sign_td + code_td) - cbex_q) * scale_t, where the queries
// are built with ex_bits = bits (cbex = sum_q (2^(bits+1) - 1) / 2).
// Blocked and pairwise run on AVX-512 (residual_fp32_avx512.cpp).
// Blocked: each token decoded once, register tile of 32 query x 12 document
// tokens; the query is kept dimension-major per thread and reused while the
// rows are byte-identical. Pairwise: the per-pair RaBitQ kernels. The two
// differ only in float summation order. Both reject invalid scales and
// nonfinite scores; an empty document scores -infinity.
float residual_maxsim_blocked(const residual_document& doc, const query_object* queries, size_t nq);
float residual_maxsim_pairwise(const residual_document& doc,
                               const query_object* queries,
                               size_t nq);
// Integer backends: each query token quantized once to int16 with its own
// scale (relative error ~1e-5 of the float kernels), exact int32 dot products,
// and one shared float epilogue, so VNNI and AMX return identical scores.
// VNNI: vpdpwssd, 16 query tokens x 12 document tokens (AVX-512 VNNI).
// AMX: tdpbusd tiles of 16 document x 16 query tokens (AMX-INT8).
bool residual_vnni_available();
bool residual_amx_available();
// `prepared`: the query's layout built once (residual_int::build_layout with
// the document's bits; query bits 16 for VNNI and amx, 8 for amx8); without
// it a per-thread layout is looked up by comparing the query rows.
float residual_maxsim_vnni(const residual_document& doc,
                           const query_object* queries,
                           size_t nq,
                           const residual_int::query_layout* prepared = nullptr);
// The VNNI MaxSim with each pair's score s also widened to s -+ delta[q] scale_t, from the same
// integer products: out = {MaxSim of the lower ends, residual_maxsim_vnni's score (bit for bit),
// MaxSim of the upper ends}.
void residual_maxsim_bounds_vnni(const residual_document& doc,
                                 const query_object* queries,
                                 size_t nq,
                                 const float* delta,
                                 const residual_int::query_layout* prepared,
                                 float out[3]);
// The AMX form: residual_maxsim_amx's score in out[1], the ends bit for bit VNNI's with qbits
// 16. Under the naive schedule it runs the decode-first loop, as naive is a scores-only reference.
void residual_maxsim_bounds_amx(const residual_document& doc,
                                const query_object* queries,
                                size_t nq,
                                size_t qbits,
                                const float* delta,
                                const residual_int::query_layout* prepared,
                                float out[3]);
// The MaxSim with, per query token q, winner[q]: the document token whose pair score is the
// maximum (the first such token on ties; -1 for an empty document), from the same products and
// epilogue, so the score is the plain kernel's bit for bit. Used by progressive reranking and
// the covariance bound. blocked, vnni and amx (qbits 16 or 8) only.
float residual_maxsim_argmax_blocked(const residual_document& doc,
                                     const query_object* queries,
                                     size_t nq,
                                     int32_t* winner);
float residual_maxsim_argmax_vnni(const residual_document& doc,
                                  const query_object* queries,
                                  size_t nq,
                                  const residual_int::query_layout* prepared,
                                  int32_t* winner);
float residual_maxsim_argmax_amx(const residual_document& doc,
                                 const query_object* queries,
                                 size_t nq,
                                 size_t qbits,
                                 const residual_int::query_layout* prepared,
                                 int32_t* winner);
// The covariance bound's variance of one document's MaxSim error:
//   sum over query tokens i, i' with winner[i] == winner[i'] of factors[winner[i]]^2 V[i][i'],
// V row-major nq x lanes (lanes: nq rounded up to 16, padding columns 0). Masked AVX-512 adds,
// nq * lanes / 16 of them.
float residual_cov_variance(
    const int32_t* winner, const float* factors, const float* V, size_t nq, size_t lanes);
// qbits 8: int8 query, half the AMX products and different scores (the amx8 kernel).
float residual_maxsim_amx(const residual_document& doc,
                          const query_object* queries,
                          size_t nq,
                          size_t qbits = 16,
                          const residual_int::query_layout* prepared = nullptr);
// Scalar reference: the same MaxSim with plain loops and double accumulation
// (residual_fp64_scalar.cpp); the float kernels differ from it by summation order
// only, the integer ones also by the int16 query quantization.
float residual_maxsim_scalar(const residual_document& doc, const query_object* queries, size_t nq);
// The AMX kernels' execution schedule, one process-wide choice (mars_search --amx-schedule):
//   optimized (default): a token block is decoded just before the first query group uses it;
//     4-bit blocks go two at a time (each query tile load serves both, four accumulator
//     chains); each stored tile folds straight into the running per-query maxima.
//   decode_first: the same, with every block decoded before any tile work.
//   naive: the straightforward reference: decode the whole document, one block per tile
//     product, store every score (tokens x query lanes), then a separate MaxSim pass.
// All three use the same decoder, query layout, integer products and float epilogue, so the
// scores are equal bit for bit.
enum class amx_schedule {
    optimized,
    decode_first,
    naive
};
void set_amx_schedule(amx_schedule schedule);
amx_schedule current_amx_schedule();
amx_schedule parse_amx_schedule(const std::string& name);  // optimized | decode-first | naive
const char* amx_schedule_name(amx_schedule schedule);
// RaBitQ-Library v0.7.0's estimate per (query token, document token) pair; 8-bit residuals only.
float residual_maxsim_rabitq(const residual_document& doc, const query_object* queries, size_t nq);
// The implementations (files residual_<arithmetic>_<isa>.cpp), and automatic: amx if available,
// else vnni, else blocked. amx8: AMX with an int8 query. rabitq: RaBitQ-Library v0.7.0's
// per-pair full estimate (mask_ip_x0_q + ip16_fxu8_avx512, core/rabitq/v070.hpp). pairwise: the
// same estimate with core/rabitq's kernels (Eigen ip_fxi for 8 bits).
enum class residual_kernel {
    blocked,
    pairwise,
    rabitq,
    vnni,
    amx,
    amx8,
    scalar,
    automatic
};
// Names: blocked | pairwise | rabitq | vnni | amx | amx8 | scalar | auto.
residual_kernel parse_residual_kernel(const std::string& name);
const char* residual_kernel_name(residual_kernel kernel);
residual_kernel resolve(residual_kernel kernel);  // automatic -> the implementation it picks here
// The argmax form of `kernel` once resolved (blocked, vnni, amx, amx8); throws otherwise.
float residual_maxsim_argmax(const residual_document& doc,
                             const query_object* queries,
                             size_t nq,
                             residual_kernel kernel,
                             const residual_int::query_layout* prepared,
                             int32_t* winner);
// Whether `kernel` resolves to one with an argmax form.
bool residual_has_argmax(residual_kernel kernel);
// The query bits an integer kernel's layout uses (16, or 8 for amx8); 0 for
// the float and scalar kernels, which take no prepared layout.
size_t residual_query_bits(residual_kernel kernel);
// The MaxSim with `kernel`; automatic resolves here.
float residual_maxsim(const residual_document& doc,
                      const query_object* queries,
                      size_t nq,
                      residual_kernel kernel,
                      const residual_int::query_layout* prepared = nullptr);
}  // namespace mars::kernels
