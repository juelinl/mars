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
struct tier_source;
struct query_object;

namespace search {
// A residual tier file (residual_format.hpp), checked against the index on open. A token's record
// holds its residual codes and scale; its sign bits come from the one-bit codes (the index's, or
// a flat record's) and are not stored again.
class residual_store {
public:
    // Opens `path` and checks it against `index`, including a hash of the index's one-bit codes.
    // The checks run on `team`.
    residual_store(const std::string& path, const tier_source& source, const exec::team& team);
    // Lean open: checks sizes, mapping and rotation against the index, and the codes' hash against
    // expected_signs (from another verified file) instead of hashing the index's codes, which a
    // served index does not hold.
    residual_store(const std::string& path,
                   const tier_source& source,
                   uint64_t expected_signs,
                   const exec::team& team);
    // A store without a file that scores `bits`-bit records (score_record, score_signed) of
    // `like`'s index, e.g. the 8-bit records progressive reranking rebuilds from the two planes.
    // It reads nothing; configure its kernel, prefetch and sign codes like a file's store.
    residual_store(const residual_store& like, unsigned bits);
    ~residual_store();
    residual_store(const residual_store&) = delete;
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
                        size_t num_query_tokens,
                        kernels::residual_int::query_layout& out) const;
    // As prepare_rerank, derived from `from`, the same query rows' layout for another store's code
    // bits: a copy with new centering terms when both quantize the query alike
    // (kernels::rebit_layout), else built anew.
    bool prepare_rerank_from(const kernels::residual_int::query_layout& from,
                             const query_object* queries,
                             size_t num_query_tokens,
                             kernels::residual_int::query_layout& out) const;
    // How records are read from SSD (io/fetch.hpp; default inline io_uring). Set before workers
    // start.
    void use_fetch(const io::fetch_config& config);
    const io::fetch_config& fetch() const;
    // Loads the whole file into DRAM and checks every scale, on `team`. Call before workers
    // start; the store and the sign provider must outlive the readers, and the copy is never
    // reloaded or changed.
    void load_resident(const exec::team& team);
    // Opens the file again with O_DIRECT for the batch reads below and makes read_document() use
    // it. Call before workers start; score() keeps buffered reads.
    void enable_direct_reads();
    // A document's records in the DRAM copy (nullptr for an empty document); needs load_resident().
    const uint8_t* resident_document(size_t doc) const;
    float score_resident(size_t doc, const query_object* queries, size_t num_query_tokens) const;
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
                size_t num_query_tokens,
                double& read_ms,
                double& score_ms) const;
    // Scores one document from its codes-then-scales records (any storage).
    float score_record(size_t doc,
                       const uint8_t* records,
                       const query_object* queries,
                       size_t num_query_tokens,
                       const kernels::residual_int::query_layout* prepared = nullptr) const;

    // docs' page-aligned extents for reading their records with fetch_batch / fetch_job (needs
    // enable_direct_reads()), and one document's score from its record and sign words.
    std::vector<io::fetch_extent> extents(const std::vector<size_t>& docs) const;
    // The O_DIRECT tier file for fetch_batch / fetch_job: one file, or its stripes over several
    // drives.
    const io::striped_file& direct_file() const;
    float score_signed(size_t doc,
                       const uint8_t* record,
                       const uint8_t* signs,
                       const query_object* queries,
                       size_t num_query_tokens,
                       const kernels::residual_int::query_layout* prepared = nullptr) const;
    // score_signed and, per query token, its winning document token
    // (kernels::residual_maxsim_argmax). Returns false (score and winner untouched) when the
    // store's kernel has no argmax form; blocked, VNNI and AMX have one.
    bool score_signed_argmax(size_t doc,
                             const uint8_t* record,
                             const uint8_t* signs,
                             const query_object* queries,
                             size_t num_query_tokens,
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
    double clear_seconds = 0, fill_seconds = 0, emit_wait_seconds = 0;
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
// One plane's records from `count` tokens' 8-bit records in token order (each padded code bytes,
// then its float scale, as encode_residual_record writes them): high, each token's top 4 bits
// then 16 x its scale; low, its bottom 4 bits. The records of the plane files mars_build
// writes (tiers residual_hi and residual_lo; the low plane is codes-only, a v3 file).
void residual_plane_records(
    const uint8_t* records, size_t count, size_t padded, bool high, uint8_t* out);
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
// As score_disk_residual_buffer, with explicit sign words (count * padded / 8 bytes in token
// order), e.g. decoded from a fetched flat record.
float score_disk_residual_signed(
    const tier_source& source,
    size_t first_token,
    size_t count,
    const uint8_t* records,
    const uint8_t* sign_words,
    const query_object* queries,
    size_t num_query_tokens,
    size_t bits = 4,
    kernels::residual_kernel kernel = kernels::residual_kernel::kBlocked,
    const kernels::residual_int::query_layout* prepared = nullptr);
// Identity of an index's one-bit codes, document mapping and rotation:
// {n, d, padded_dim, docs, sign hash, mapping hash, rotation hash}. Hashes the codes (slow).
std::array<uint64_t, 7> index_identity(const tier_source& source, const exec::team& team);
// The same without the sign hash (element 4 is zero); needs no document codes.
std::array<uint64_t, 7> index_shape_identity(const tier_source& source, const exec::team& team);
// The scalar reference and the blocked kernel on their own, for comparison tests.
float score_disk_residual_scalar(const tier_source& source,
                                 size_t first_token,
                                 size_t count,
                                 const uint8_t* records,
                                 const query_object* queries,
                                 size_t num_query_tokens,
                                 const uint8_t* sign_codes = nullptr,
                                 size_t bits = 4);
float score_disk_residual_blocked(const tier_source& source,
                                  size_t first_token,
                                  size_t count,
                                  const uint8_t* records,
                                  const query_object* queries,
                                  size_t num_query_tokens,
                                  const uint8_t* sign_codes = nullptr,
                                  size_t bits = 4);
// One document's score from its records, with the sign bits from sign_codes or the index's
// one-bit codes. Exposed for format and score correctness tests.
float score_disk_residual_buffer(
    const tier_source& source,
    size_t first_token,
    size_t count,
    const uint8_t* records,
    const query_object* queries,
    size_t num_query_tokens,
    const uint8_t* sign_codes = nullptr,
    size_t bits = 4,
    kernels::residual_kernel kernel = kernels::residual_kernel::kBlocked,
    const kernels::residual_int::query_layout* prepared = nullptr);
}  // namespace search
}  // namespace mars
