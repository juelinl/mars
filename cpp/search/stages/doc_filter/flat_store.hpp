#pragma once
// The flat tier: one flat one-bit record per document, in DRAM or on SSD (read with O_DIRECT).
// Refinement scores a candidate's record with the one-bit
// MaxSim kernels. flat_image builds the file.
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
struct tier_source;
struct one_bit_index;
struct query_object;

namespace kernels {
struct refine_tables;
}

namespace storage {
class persisted_ivf;
}  // namespace storage

namespace search {
// The flat file: a header page, a table of record offsets, then one record per document, so a
// document is one read. A record holds the document's one-bit sign codes, token-major (padded/8
// bytes per token, as the index stores them), padded with zeros to a multiple of 8 tokens, and no
// factors (the refinement uses 1). A record of up to a page never crosses a page boundary: it
// moves to the next page instead. Records follow `order`, a permutation of the documents, or
// document order. The header carries the index identity and the fingerprint of the persisted IVF
// built from the same index, so serving can check the IVF, flat and residual files against each
// other without the index's document codes (flat_store's lean open). The AMX and VNNI kernels
// score a record directly; the AVX-512 table kernels pack it into 32-token FastScan blocks first.
//
// The bundle names this layout 8-aligned-nofactor (format v4; files of other layouts, which
// earlier builds could write, are refused).

// The whole flat file of an in-memory index (`source` with its codes), with its records in `order`.
// identity: index_identity(source, team). ivf_identity: the fingerprint of the index's
// persisted IVF, which the header names. The buffer is a whole number of pages.
io::byte_buffer flat_image(const tier_source& source,
                           const std::vector<uint32_t>& order,
                           const std::array<uint64_t, 7>& identity,
                           uint64_t ivf_identity);
// flat_image of `index` (its codes and its IVF fingerprint, hashed on `team`) written to
// `output`, with its records in `order` or document order. Writes to a .partial file renamed when
// complete, and refuses to overwrite.
void build_disk_flat(const one_bit_index& index,
                     const std::string& output,
                     const exec::team& team,
                     const std::vector<uint32_t>* order = nullptr);

// The flat tier of one index at serving time. Configure it (use_fetch, use_refine,
// load_resident) before workers start; scoring calls are const and run on any worker.
class flat_store {
public:
    // Validates the file's identity against `source` (hashing on `team`) and opens it for
    // O_DIRECT reads. full:
    // hashes source.codes, which must be present (an in-memory index). lean: checks only the
    // shape, the document mapping and the rotation, as a searcher does; the codes' hash and the
    // IVF fingerprint the file records then verify the other tier files.
    enum class verify {
        kFull,
        kLean
    };
    flat_store(const std::string& path,
               const tier_source& source,
               const exec::team& team,
               verify mode = verify::kFull);
    // How records are read (io/fetch.hpp; default inline io_uring).
    void use_fetch(const io::fetch_config& config);
    const io::fetch_config& fetch() const;
    // The refinement kernel and query bits, 8 or 16 (default FastScan, 16; the searcher passes
    // its kernel plan's, kernels/plan.hpp); prepare_refine builds a query's tables for them.
    // prefetch: in DRAM, prefetch the record this many candidates ahead.
    void use_refine(kernels::refine_kernel kernel, size_t prefetch = 2);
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
    void prepare_refine(const query_object* queries,
                        size_t num_query_tokens,
                        kernels::refine_tables& out) const;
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
                                 size_t num_query_tokens,
                                 bool overlap,
                                 io::fetch_slot slot = io::fetch_slot::kFlat,
                                 const scored_consumer* scored = nullptr) const;
    // docs' page-aligned extents, empty for empty documents: with direct_file and score_record,
    // the pieces of fetch_and_score for a caller that reads on its own schedule (fetch_job).
    std::vector<io::fetch_extent> extents(const std::vector<size_t>& docs) const;
    // Page-mates: the documents other than `docs` whose records lie wholly in the 4 KiB pages that
    // `docs`' records occupy, ascending. Scoring them costs no reads when coalescing merges their
    // extents with the candidates'. The page index (documents by record offset, 4 bytes each) is
    // built on first use, thread-safely.
    std::vector<size_t> page_mates(const std::vector<size_t>& docs) const;
    // The O_DIRECT tier file for fetch_batch and fetch_job: one file, or its stripes over drives.
    const io::striped_file& direct_file() const;
    // Scores one record in memory, exactly as fetch_and_score does.
    float score_record(size_t doc,
                       const uint8_t* record,
                       const kernels::refine_tables& tables,
                       const query_object* queries,
                       size_t num_query_tokens) const;
    // Writes the sign words of a record's tokens in token order: doc_len x padded/8 bytes.
    void unpack_signs(size_t doc, const uint8_t* record, uint8_t* output) const;
    // Flat tier in DRAM: reads the whole file once. fetch_and_score then scores records in memory,
    // without reads, and its records point into the loaded file. The reads run on `team`.
    void load_resident(const exec::team& team);
    bool resident() const;
    size_t resident_bytes() const;
    // doc's record in the loaded file (load_resident); nullptr for an empty document.
    const uint8_t* resident_record(size_t doc) const;
    // Whether fetch_and_score reads from SSD (false in DRAM).
    bool reads() const;

private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}  // namespace search
}  // namespace mars
