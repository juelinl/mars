#pragma once
// The residual tier: per token, 4 or 8 bits per dimension beyond the one-bit code's sign, plus a
// float scale. residual_store opens a tier file, keeps it in DRAM or reads it from SSD, and scores
// documents with the rerank kernels. The functions below build, place and split the files.
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include "core/quantization.hpp"
#include "io/bulk_read.hpp"
#include "io/fetch.hpp"
#include "io/striped_file.hpp"
#include "kernels/rerank/residual.hpp"

namespace mars {
namespace exec {
class team;
}
struct mvr_index;
struct query_object;

namespace search {
// A residual tier file (residual_format.hpp), checked against the index on open. A token's record
// holds its residual codes and scale; its sign bits come from the one-bit codes (the index's, or
// a flat record's) and are not stored again.
class residual_store {
public:
    // Opens `path` and checks it against `index`, including a hash of the index's one-bit codes.
    residual_store(const std::string& path, const mvr_index& index);
    // Lean open: checks sizes, mapping and rotation against the index, and the codes' hash against
    // expected_signs (from another verified file) instead of hashing the index's codes, which may
    // be absent (a RoutingOnly index).
    residual_store(const std::string& path, const mvr_index& index, uint64_t expected_signs);
    ~residual_store();
    residual_store(const residual_store&) = delete;
    // Sign codes for scoring when the index holds none (a lean, RoutingOnly index): n * padded / 8
    // bytes in token order, bit j of byte i = dimension 8 i + j. Set before starting workers; the
    // codes must outlive scoring calls. The identity check at construction still uses the
    // original codes.
    void use_sign_codes(const uint8_t* codes);
    // The rerank kernel for every score (default blocked). Set before workers start.
    void use_kernel(kernels::residual_kernel kernel);
    kernels::residual_kernel kernel() const;  // as configured (automatic is not resolved)
    // In DRAM: reranking prefetches the record this many shortlisted documents ahead (0: none).
    void use_prefetch(size_t documents);
    size_t prefetch() const;
    // A query's layout for the configured integer kernel (vnni, amx, amx8), built once and passed
    // to the scoring calls below as `prepared`. Returns false (out untouched) for the float and
    // scalar kernels. Without a prepared layout the integer kernels compare the query rows on
    // every document to find their per-thread one.
    bool prepare_rerank(const query_object* queries,
                        size_t nq,
                        kernels::residual_int::query_layout& out) const;
    // As prepare_rerank, derived from `from`, the same query rows' layout for another store's code
    // bits: a copy with new centering terms when both quantize the query alike
    // (kernels::rebit_layout), else built anew.
    bool prepare_rerank_from(const kernels::residual_int::query_layout& from,
                             const query_object* queries,
                             size_t nq,
                             kernels::residual_int::query_layout& out) const;
    // How records are read from SSD (io/fetch.hpp; default inline io_uring). Set before workers
    // start.
    void use_fetch(const io::fetch_config& config);
    const io::fetch_config& fetch() const;
    // Loads the whole file into DRAM and checks every scale. Call before
    // workers start; the store and the sign provider must outlive the readers, and the copy is
    // never reloaded or changed.
    void load_resident();
    // Opens the file again with O_DIRECT for the batch reads below and makes read_document() use
    // it. Call before workers start; score() keeps buffered reads.
    void enable_direct_reads();
    // A document's records in the DRAM copy (nullptr for an empty document); needs load_resident().
    const uint8_t* resident_document(size_t doc) const;
    float score_resident(size_t doc, const query_object* queries, size_t nq) const;
    size_t resident_bytes() const;
    bool resident() const;  // loaded into DRAM
    size_t bytes_per_token() const;
    size_t residual_bits() const;  // 4 or 8; build rerank queries with ex_bits = residual_bits()
    // False for a codes-only file (a v3 low plane): read only to rebuild records; scoring
    // it throws.
    bool scales() const;
    // A document's records as written (all codes, then all scales).
    std::vector<uint8_t> read_document(size_t doc) const;
    // Reads (buffered, or from DRAM) and scores one document, reporting both times; the reference
    // path.
    float score(size_t doc,
                const query_object* queries,
                size_t nq,
                double& read_ms,
                double& score_ms) const;
    // Scores one document from its codes-then-scales records (any storage).
    float score_record(size_t doc,
                       const uint8_t* records,
                       const query_object* queries,
                       size_t nq,
                       const kernels::residual_int::query_layout* prepared = nullptr) const;

    // score_batch_direct's read statistics (io::fetch_timing).
    struct batch_metrics {
        double fetch_ms = 0, compute_ms = 0, span_ms = 0;
        size_t reads = 0, bytes = 0;
        double blocked_ms = 0;
    };

    // Reads docs' records with O_DIRECT in the tier's fetch mode (io/fetch.hpp; the cross mode
    // reads as stream here) and scores them on `team`. `overlap` applies to the inline mode
    // (false: every read finishes before scoring). Needs enable_direct_reads(). sign_words(i,
    // scratch), when given, supplies docs[i]'s sign words (count * padded / 8 bytes, in token
    // order) instead of the configured sign provider.
    using sign_source = std::function<const uint8_t*(size_t, std::vector<uint64_t>&)>;
    std::vector<float> score_batch_direct(
        const exec::team& team,
        const std::vector<size_t>& docs,
        const query_object* queries,
        size_t nq,
        bool overlap,
        batch_metrics* metrics = nullptr,
        const sign_source* sign_words = nullptr,
        const kernels::residual_int::query_layout* prepared = nullptr) const;
    // The pieces of score_batch_direct, for a caller that reads on its own schedule (the
    // cross-query pipeline): docs' page-aligned extents, the O_DIRECT descriptor, and one
    // document's score from its record and externally supplied sign words.
    std::vector<io::fetch_extent> extents(const std::vector<size_t>& docs) const;
    int direct_fd() const;
    // The O_DIRECT tier file for fetch_batch / fetch_job: one file, or its stripes over several
    // drives.
    const io::striped_file& direct_file() const;
    float score_signed(size_t doc,
                       const uint8_t* record,
                       const uint8_t* signs,
                       const query_object* queries,
                       size_t nq,
                       const kernels::residual_int::query_layout* prepared = nullptr) const;
    // score_signed and, per query token, its winning document token
    // (kernels::residual_maxsim_argmax). Returns false (score and winner untouched) when the
    // store's kernel has no argmax form; blocked, VNNI and AMX have one.
    bool score_signed_argmax(size_t doc,
                             const uint8_t* record,
                             const uint8_t* signs,
                             const query_object* queries,
                             size_t nq,
                             const kernels::residual_int::query_layout* prepared,
                             int32_t* winner,
                             float& score) const;

private:
    struct impl;
    std::unique_ptr<impl> state_;
};

// One token's residual record (padded * bits / 8 code bytes, then the float scale) from its
// rotated row and sign bits. The row must be finite and nonzero.
void encode_residual_record(const float* rotated,
                            size_t padded_dim,
                            const uint8_t* signs,
                            size_t bits,
                            scale_search search,
                            uint8_t* out);
// The whole grouped residual file in memory, documents in `order` (or grouped by size without
// one; see residual_format::plan_pages). `records`: every token's record in token order, as
// encode_residual_record writes them (or an encoded residual<b>.rec holds them). `identity`:
// index_identity of the index whose signs the records carry. The buffer is a whole number of
// pages. scales false: the records are codes only (padded_dim * bits / 8 bytes each) and the file
// is v3 (a low plane).
io::byte_buffer grouped_residual_image(const std::array<uint64_t, 7>& identity,
                                       const std::vector<int>& doc_lens,
                                       size_t padded_dim,
                                       size_t bits,
                                       const std::vector<uint32_t>* order,
                                       const uint8_t* records,
                                       bool scales = true);
// read(first_token, tokens, dst): fills dst with those tokens' records (codes then scale, as
// grouped_residual_image's `records` holds them); called concurrently.
using residual_record_reader = std::function<void(size_t first_token, size_t tokens, uint8_t* dst)>;
// emit(offset, data, bytes): receives one window of the file; data is valid until it returns.
using residual_window_sink =
    std::function<void(uint64_t offset, const uint8_t* data, uint64_t bytes)>;

// Where grouped_residual_stream's time went: clearing windows, laying them out, and waiting for
// the previous window's emit.
struct residual_stream_stats {
    double clear_s = 0, fill_s = 0, emit_wait_s = 0;
    size_t windows = 0, documents = 0;
};

// grouped_residual_image's file without the whole image in memory. The file is laid out `window`
// bytes (whole pages) at a time, and each window is handed to `emit` in file order, one call at a
// time, on a background thread while the next window is laid out. read_threads: threads laying
// out a window, each blocking in `read` (0: four per OpenMP thread). Returns the file size.
uint64_t grouped_residual_stream(const std::array<uint64_t, 7>& identity,
                                 const std::vector<int>& doc_lens,
                                 size_t padded_dim,
                                 size_t bits,
                                 const std::vector<uint32_t>* order,
                                 uint64_t window,
                                 const residual_record_reader& read,
                                 const residual_window_sink& emit,
                                 bool scales = true,
                                 residual_stream_stats* stats = nullptr,
                                 int read_threads = 0);
// The high and low planes of an 8-bit residual file, for progressive reranking: two 4-bit residual
// files in the 8-bit file's document order. The high plane holds each code's top 4 bits
// with factor 16 x the 8-bit factor, so the 4-bit kernels score it as the 8-bit score with every
// code's low 4 bits at their midpoint 7.5. The low plane holds only the bottom 4 bits (a
// v3 codes-only file: the 8-bit factor is the high plane's / 16) and is read only together with
// the high plane (residual_plane_record). A v2 low plane, which also holds the 8-bit factors, is
// read as well. `residual8`: a grouped (v2, layout 3) 8-bit file, one file or striped; doc_lens:
// tokens per document. Returns {high, low} images.
std::pair<io::byte_buffer, io::byte_buffer> residual_plane_images(const std::string& residual8,
                                                                  const std::vector<int>& doc_lens);
// One of residual_plane_images' planes (high or low) without the 8-bit file or either image in
// memory: grouped_residual_stream lays the plane out `window` bytes at a time and each document's
// 8-bit record is read and split as its window needs it, so memory stays near one window however
// large the file. emit receives the windows in file order; the bytes equal the image's. Returns
// the plane file's size. read_threads as grouped_residual_stream's.
uint64_t residual_plane_stream(const std::string& residual8,
                               const std::vector<int>& doc_lens,
                               bool high,
                               uint64_t window,
                               const residual_window_sink& emit,
                               int read_threads = 0);
// One document's 8-bit residual record (count x padded code bytes, then count factors), byte for
// byte the 8-bit file's, from its high-plane record (count x padded / 2 code bytes, then count
// factors 16 f8) and its low-plane record. The factors are the low record's (low_scales, a v2 low
// plane), else the high plane's / 16.
void residual_plane_record(const uint8_t* high,
                           const uint8_t* low,
                           size_t count,
                           size_t padded_dim,
                           uint8_t* out,
                           bool low_scales = true);
// Full-corpus, byte-preserving repack of a grouped file, with `order`: documents placed in that
// order (see residual_format::plan_pages), else grouped by size. expected_signs: open the source
// leanly (a RoutingOnly index; see the store's lean constructor) instead of hashing the index's
// codes.
void repack_disk_residual(const mvr_index& index,
                          const std::string& source,
                          const std::string& output,
                          const std::vector<uint32_t>* order = nullptr,
                          const uint64_t* expected_signs = nullptr);
// As score_disk_residual_buffer, with explicit sign words (count * padded / 8 bytes in token
// order), e.g. decoded from a fetched flat record.
float score_disk_residual_signed(
    const mvr_index& index,
    size_t first_token,
    size_t count,
    const uint8_t* records,
    const uint8_t* sign_words,
    const query_object* queries,
    size_t nq,
    size_t bits = 4,
    kernels::residual_kernel kernel = kernels::residual_kernel::blocked,
    const kernels::residual_int::query_layout* prepared = nullptr);
// Identity of an index's one-bit codes, document mapping and rotation:
// {n, d, padded_dim, docs, sign hash, mapping hash, rotation hash}. Hashes the codes (slow).
std::array<uint64_t, 7> index_identity(const mvr_index& index);
// The same without the sign hash (element 4 is zero); needs no document codes.
std::array<uint64_t, 7> index_shape_identity(const mvr_index& index);
// The pairwise and blocked kernels on their own, for comparison tests.
float score_disk_residual_pairwise(const mvr_index& index,
                                   size_t first_token,
                                   size_t count,
                                   const uint8_t* records,
                                   const query_object* queries,
                                   size_t nq,
                                   const uint8_t* sign_codes = nullptr,
                                   size_t bits = 4);
float score_disk_residual_blocked(const mvr_index& index,
                                  size_t first_token,
                                  size_t count,
                                  const uint8_t* records,
                                  const query_object* queries,
                                  size_t nq,
                                  const uint8_t* sign_codes = nullptr,
                                  size_t bits = 4);
// One document's score from its records, with the sign bits from sign_codes or the index's
// one-bit codes. Exposed for format and score correctness tests.
float score_disk_residual_buffer(
    const mvr_index& index,
    size_t first_token,
    size_t count,
    const uint8_t* records,
    const query_object* queries,
    size_t nq,
    const uint8_t* sign_codes = nullptr,
    size_t bits = 4,
    kernels::residual_kernel kernel = kernels::residual_kernel::blocked,
    const kernels::residual_int::query_layout* prepared = nullptr);
}  // namespace search
}  // namespace mars
