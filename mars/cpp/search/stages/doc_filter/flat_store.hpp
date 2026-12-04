#pragma once
// The flat tier: one flat one-bit record per document, in DRAM, on SSD (read with O_DIRECT), or
// gathered from the DRAM-resident IVF. Refinement scores a candidate's record with the one-bit
// MaxSim kernels. Also builds and relayouts the flat file.
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "io/bulk_read.hpp"
#include "io/fetch.hpp"
#include "io/striped_file.hpp"
#include "kernels/plan.hpp"

namespace mars {
namespace exec {
class team;
}
struct mvr_index;
struct query_object;

namespace kernels {
struct refine_tables;
}

namespace storage {
class persisted_ivf;
class ivf_lookup;
}  // namespace storage

namespace search {
// The flat file: a header page, a table of record offsets, then one record per document, so a
// document is one read. A record holds the document's one-bit sign codes, padded to the layout's
// token block, then one factor per token slot (zero for padding). With 32-token blocks that is
// ceil(len / 32) FastScan blocks of 32 x padded/8 code bytes, then 32 x ceil(len / 32) factors.
// Records follow `order`, a permutation of the documents, or document order. The header carries
// the index identity and the fingerprint of the persisted IVF built from the same index, so
// serving can check the IVF, flat and residual files against each other without the index's
// document codes (flat_store's lean open).
// A layout is named TOKENS-PLACEMENT: 32-aligned, 32-compact, 8-aligned or 8-compact.
//   TOKENS, the block a record is padded to. 32: FastScan blocks, the in-memory refinement
//     layout. 8: token-major sign codes; smaller records and denser pages, read directly by the
//     AMX kernel and packed into 32-token blocks per record for the AVX-512 kernels.
//   PLACEMENT. aligned: a record of up to a page never crosses a page boundary; it moves to the
//     next page instead. compact: records back to back; smaller, but some reads span two pages.
//     Reads are 4 KiB-aligned either way.
// A -fp16 or -nofactor suffix (e.g. 8-aligned-nofactor) sets `scales`: factors stored as fp16,
// or not at all (sign codes only; the refinement then uses 1, see storage::factor_format). Files
// with fp32 factors are format v3, the others v4. The names page, packed, page8 and packed8 are
// also accepted, for 32-aligned, 32-compact, 8-aligned and 8-compact, as are the placements page
// (aligned) and packed (compact).
// chunk_bytes: file bytes encoded per parallel chunk, a page multiple.
struct flat_build_options {
    std::string placement = "aligned";
    uint64_t chunk_bytes = uint64_t(256) << 20;
    size_t block = 32;
    std::string scales = "fp32";  // fp32 | fp16 | none
};

// A flat layout name (either form above) -> its block, placement and scales; `canonical` gets the
// TOKENS-PLACEMENT name with its suffix.
flat_build_options flat_layout_options(const std::string& name, std::string* canonical = nullptr);
// Writes the flat file of `index` to `output`, with its records in `order` or document order.
// Writes to a .partial file renamed when complete, and refuses to overwrite.
void build_disk_flat(const mvr_index& index,
                     const std::string& output,
                     const std::vector<uint32_t>* order = nullptr,
                     const flat_build_options& options = {});
// Rewrites a flat file with its records placed in `order`, as build_disk_flat lays them out for
// that order. Each record is copied, or converted when `options` asks for another format. The
// index needs only its document mapping (RoutingOnly), not the codes.
void relayout_disk_flat(const mvr_index& index,
                        const std::string& source,
                        const std::string& output,
                        const std::vector<uint32_t>& order,
                        const flat_build_options& options = {});

// The whole flat file of `index` in memory, with its records in `order` and `options`' layout,
// built straight from the index's codes and factors: byte for byte what relayout_disk_flat writes
// from build_disk_flat's file of the same index. identity: index_identity(index). ivf_identity:
// the fingerprint of the index's persisted IVF, which the header names. The buffer is a whole
// number of pages.
io::byte_buffer flat_image(const mvr_index& index,
                           const std::vector<uint32_t>& order,
                           const flat_build_options& options,
                           const std::array<uint64_t, 7>& identity,
                           uint64_t ivf_identity);

// The flat tier of one index at serving time. Configure it (use_fetch, use_refine, load_resident
// or use_ivf) before workers start; scoring calls are const and run on any worker.
class flat_store {
public:
    // Validates the file's identity against the index and opens it for O_DIRECT reads. full:
    // hashes the index's one-bit codes, which must be loaded. lean: checks only sizes, mapping
    // and rotation, for a RoutingOnly index; the codes' hash and the IVF fingerprint then verify
    // the other files.
    enum class verify {
        full,
        lean
    };
    flat_store(const std::string& path, const mvr_index& index, verify mode = verify::full);
    // How records are read (io/fetch.hpp; default inline io_uring).
    void use_fetch(const io::fetch_config& config);
    const io::fetch_config& fetch() const;
    // The refinement kernel and query bits, 8 or 16 (default FastScan, 16; the searcher passes
    // its kernel plan's, kernels/plan.hpp); prepare_refine builds a query's tables for them.
    // prefetch: in DRAM, prefetch the record this many candidates ahead.
    void use_refine(kernels::refine_kernel kernel, size_t query_bits, size_t prefetch = 0);
    // Hash of the one-bit codes, as the residual files' headers record it.
    uint64_t signs_identity() const;
    uint64_t ivf_identity() const;  // persisted IVF fingerprint (ivf_fingerprint)
    ~flat_store();
    flat_store(const flat_store&) = delete;
    flat_store& operator=(const flat_store&) = delete;
    // A document's record size in bytes; 0 for an empty document.
    size_t record_bytes(size_t doc) const;

    // Times in milliseconds and read counters of one fetch_and_score.
    struct batch_metrics {
        double fetch_ms = 0, compute_ms = 0, span_ms = 0;
        size_t reads = 0, bytes = 0;
        double blocked_ms = 0;
    };

    // fetch_and_score's output: each document's score and record, and the metrics.
    struct fetch_result {
        std::vector<float> scores;
        std::vector<const uint8_t*> records;
        batch_metrics metrics;
    };

    // A query's refinement tables for the configured kernel and query bits (FastScan tables or AMX
    // tiles), built once and shared by all workers.
    void prepare_refine(const query_object* queries, size_t nq, kernels::refine_tables& out) const;
    // Fetches docs' records in the flat tier's fetch mode (io/fetch.hpp; cross reads as stream
    // here) into `slot` and scores them on `team`. overlap applies to inline: false makes every
    // read finish before scoring. records[i] points at docs[i]'s record and stays valid until the
    // next read into `slot` on the same team. scored: when given, it is called with
    // (i, score, record, worker) as each record is scored, and the reads do not keep the records:
    // result.records stays empty and inline reads go through the fetch window.
    using scored_consumer = std::function<void(size_t, float, const uint8_t*, size_t)>;
    fetch_result fetch_and_score(const exec::team& team,
                                 const std::vector<size_t>& docs,
                                 const kernels::refine_tables& tables,
                                 const query_object* queries,
                                 size_t nq,
                                 bool overlap,
                                 io::fetch_slot slot = io::fetch_slot::flat,
                                 const scored_consumer* scored = nullptr) const;
    // docs' page-aligned extents, empty for empty documents. With direct_file and scorer, these
    // are the pieces of fetch_and_score for a caller that reads on its own schedule (the
    // cross-query pipeline).
    std::vector<io::fetch_extent> extents(const std::vector<size_t>& docs) const;
    // Page-mates: the documents other than `docs` whose records lie wholly in the 4 KiB pages that
    // `docs`' records occupy, ascending. Scoring them costs no reads when coalescing merges their
    // extents with the candidates'. The page index (documents by record offset, 4 bytes each) is
    // built on first use, thread-safely.
    std::vector<size_t> page_mates(const std::vector<size_t>& docs) const;
    int direct_fd() const;  // the O_DIRECT descriptor (the first stripe's when striped)
    // The O_DIRECT tier file for fetch_batch and fetch_job: one file, or its stripes over drives.
    const io::striped_file& direct_file() const;
    // A query's scorer over its prepared tables, which must outlive the scorer.
    using record_scorer = std::function<float(size_t doc, const uint8_t* record)>;
    record_scorer scorer(const kernels::refine_tables& tables,
                         const query_object* queries,
                         size_t nq) const;
    // Scores one record in memory, exactly as fetch_and_score and the scorer do.
    float score_record(size_t doc,
                       const uint8_t* record,
                       const kernels::refine_tables& tables,
                       const query_object* queries,
                       size_t nq) const;
    // Writes the sign words of a record's tokens in token order: doc_len x padded/8 bytes.
    void unpack_signs(size_t doc, const uint8_t* record, uint8_t* output) const;
    // Flat tier in DRAM: reads the whole file once. fetch_and_score then scores records in memory,
    // without reads, and its records point into the loaded file.
    void load_resident();
    bool resident() const;
    size_t resident_bytes() const;
    // doc's record in the loaded file (load_resident); nullptr for an empty document.
    const uint8_t* resident_record(size_t doc) const;
    // IVF source (flat tier location "ivf"): records are gathered from the DRAM-resident IVF
    // through the lookup index (storage/ivf_lookup.hpp) instead of read, byte for byte the flat
    // file's records. Checks that the IVF is in DRAM and is the one this flat file names
    // (fingerprint), that the lookup was built for it and covers every token, and that every
    // token's IVF position carries its document ID. fetch_and_score then gathers each candidate's
    // record into `slot`'s arena on the team, valid until the next gather into that slot on the
    // same team, and scores it without reads.
    void use_ivf(std::shared_ptr<const storage::persisted_ivf> resident_ivf,
                 std::shared_ptr<const storage::ivf_lookup> lookup);
    bool ivf_source() const;
    // Writes doc's record (record_bytes(doc) bytes) gathered from the IVF.
    void gather_record(size_t doc, uint8_t* output) const;
    size_t lookup_bytes() const;  // the lookup index's memory
    // Whether fetch_and_score reads from SSD (false in DRAM or when sourced from the IVF).
    bool reads() const;

private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}  // namespace search
}  // namespace mars
