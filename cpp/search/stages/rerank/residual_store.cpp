// The residual tier's reader: opening and validating a file, the DRAM copy, buffered and O_DIRECT
// reads, and scoring documents with the rerank kernels.
#include "search/stages/rerank/residual_store.hpp"
#include <fcntl.h>
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <parallel/algorithm>
#include <stdexcept>
#include <system_error>
#include "core/query.hpp"
#include "exec/team.hpp"
#include "io/bulk_read.hpp"
#include "io/fetch.hpp"
#include "io/load_steps.hpp"
#include "io/striped_file.hpp"
#include "io/uring_reader.hpp"
#include "kernels/rerank/query_layout.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/one_bit_index.hpp"
#include "search/stages/rerank/residual_format.hpp"

namespace mars::search {
using namespace residual_format;

struct residual_store::impl {
    tier_source source;  // refers to the searcher's (or a test's) shape and rotation
    // The tier file for buffered reads: one file, or its stripes (io/striped_file.hpp).
    io::striped_handle file;
    file_header header;
    std::string path;
    std::unique_ptr<io::striped_handle> direct;  // O_DIRECT, the same file(s)
    kernels::residual_kernel kernel = kernels::residual_kernel::kBlocked;
    size_t prefetch = 0;  // use_prefetch
    io::fetch_config fetch;
    size_t align = kPageBytes;  // O_DIRECT read granularity (resolved on the direct descriptor)
    // The DRAM copy (load_resident), and each document's location.
    io::byte_buffer resident;
    std::vector<doc_location> locations;
    page_header pages;
    bool codes_only = false;  // v3: codes without scales (a low plane)

    size_t token_bytes() const {
        return header.padded_dim * header.residual / 8 + (codes_only ? 0 : 4);
    }

    void need_scales() const {
        if (codes_only)
            throw std::logic_error(
                "disk residual: a codes-only file (low plane) has no scales to score");
    }

    // Opens the file and checks the magic and version, the identity against the source, and that
    // every document's extent is where the layout puts it, inside the file and not overlapping.
    impl(const std::string& path,
         const tier_source& source,
         const uint64_t* expected_signs = nullptr)
        : source(source), file(path, O_RDONLY), path(path) {
        char actual[8];
        io::pread_striped(file.view(), actual, 8, 0);
        io::pread_striped(file.view(), &header, sizeof(header), 8);
        const bool grouped = header.version == 2 && !std::memcmp(actual, kPagedMagic, 8);
        codes_only = header.version == 3 && !std::memcmp(actual, kCodesMagic, 8);
        if ((!grouped && !codes_only) || header.resident != 1 ||
            (header.residual != 4 && header.residual != 8))
            throw std::runtime_error(
                "expected disk residual format v2 or v3 with 4- or 8-bit residuals");
        // With expected_signs the codes' hash comes from another verified file.
        auto h = expected_signs ? shape_identity(source) : identity(source);
        if (expected_signs)
            h.signs = *expected_signs;
        if (header.num_tokens != h.num_tokens || header.dim != h.dim ||
            header.padded_dim != h.padded_dim || header.num_docs != h.num_docs ||
            header.signs != h.signs || header.mapping != h.mapping || header.rotation != h.rotation)
            throw std::runtime_error("disk residual store/index identity mismatch");
        const uint64_t file_size = file.size();
        io::pread_striped(file.view(), &pages, sizeof(pages), 96);
        if (pages.layout != 3 || pages.page_size != kPageBytes ||
            header.converted != header.num_docs || pages.file_end != file_size ||
            pages.file_end % kPageBytes || pages.body_end != pages.file_end)
            throw std::runtime_error("invalid disk residual page header (expected grouped)");
        locations.resize(header.num_docs);
        io::pread_striped(
            file.view(), locations.data(), locations.size() * sizeof(doc_location), 128);
        const uint64_t next = align_page(128 + locations.size() * sizeof(doc_location));
        std::vector<std::pair<uint64_t, uint64_t>> spans;
        for (size_t d = 0; d < locations.size(); ++d) {
            auto loc = locations[d];
            uint64_t bytes = source.shape.doc_len(d) * token_bytes();
            if (loc.tail != kMissing)
                throw std::runtime_error("grouped document has split tail");
            if (!bytes) {
                if (loc.body != kMissing)
                    throw std::runtime_error("empty grouped document has extent");
                continue;
            }
            if (loc.body < next || loc.body >= pages.file_end || bytes > pages.file_end - loc.body)
                throw std::runtime_error("invalid grouped extent");
            // A whole document starting at offset s within a page touches ceil(L / P) pages iff s
            // plus its remainder fits in a page; exact-page lengths start at 0.
            uint64_t offset = loc.body % kPageBytes, remainder = bytes % kPageBytes;
            if ((!remainder && offset) || offset + remainder > kPageBytes)
                throw std::runtime_error("grouped extent exceeds minimum page coverage");
            spans.emplace_back(loc.body, loc.body + bytes);
        }
        // Sorted on all threads: there may be millions of documents.
        __gnu_parallel::sort(spans.begin(), spans.end());
        for (size_t i = 1; i < spans.size(); ++i)
            if (spans[i].first < spans[i - 1].second)
                throw std::runtime_error("overlapping grouped documents");
        if ((spans.empty() ? next : align_page(spans.back().second)) != pages.file_end)
            throw std::runtime_error("grouped file length mismatch");
    }

    // A store without a file that scores `bits`-bit records of `like`'s index (scorer()).
    impl(const impl& like, unsigned bits) : source(like.source), header(like.header) {
        header.residual = bits;
    }

    void check_doc(size_t doc) const {
        if (doc >= header.num_docs)
            throw std::runtime_error("document missing from disk residual store");
    }

    // Buffered read of a document's records.
    void read(size_t doc, uint8_t* records, size_t bytes) const {
        check_doc(doc);
        if (!file.is_open())
            throw std::logic_error("disk residual: a scorer without a file has nothing to read");
        io::pread_striped(file.view(), records, bytes, locations[doc].body);
    }
};

residual_store::residual_store(const std::string& path, const tier_source& source)
    : state_(std::make_unique<impl>(path, source)) {}

residual_store::residual_store(const std::string& path,
                               const tier_source& source,
                               uint64_t expected_signs)
    : state_(std::make_unique<impl>(path, source, &expected_signs)) {}

residual_store::residual_store(const residual_store& like, unsigned bits)
    : state_(std::make_unique<impl>(*like.state_, bits)) {
    if (bits != 4 && bits != 8)
        throw std::invalid_argument("residual scorer bits must be 4 or 8");
}

residual_store::~residual_store() = default;

void residual_store::enable_direct_reads() {
#ifdef O_DIRECT
    state_->direct = std::make_unique<io::striped_handle>(state_->path, O_RDONLY | O_DIRECT);
    state_->align = io::direct_align(state_->direct->view().first_fd(), state_->fetch.align);
#else
    throw std::runtime_error("O_DIRECT unavailable");
#endif
}

void residual_store::load_resident() {
    auto& state = *state_;
    if (!state.resident.empty())
        return;
    io::load_timer read_step("residual.read", state.file.size());
    io::byte_buffer snapshot(size_t(state.file.size()));
    io::bulk_read(state.path, 0, snapshot.data(), snapshot.size());
    read_step.stop();
    io::load_timer check_step("residual.check");
    // Check every scale before the copy is published.
    std::exception_ptr error;
    std::mutex error_mutex;
#pragma omp parallel for schedule(dynamic, 4096)
    for (size_t doc = 0; doc < state.header.num_docs; ++doc) {
        try {
            const size_t count = state.source.shape.doc_len(doc);
            if (!count)
                continue;
            const auto offset = state.locations[doc].body;
            const size_t bytes = count * state.token_bytes();
            if (offset > snapshot.size() || bytes > snapshot.size() - offset)
                throw std::runtime_error("resident residual extent exceeds snapshot");
            for (size_t t = 0; t < count && !state.codes_only; ++t) {
                float factor;
                std::memcpy(&factor,
                            snapshot.data() + offset +
                                count * (state.header.padded_dim * state.header.residual / 8) +
                                4 * t,
                            4);
                if (!(factor >= 0) || !std::isfinite(factor))  // 0: a zero vector (encode_record)
                    throw std::runtime_error("invalid resident disk residual factor");
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error)
                error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
    state.resident = std::move(snapshot);
}

const uint8_t* residual_store::resident_document(size_t doc) const {
    const auto& state = *state_;
    if (state.resident.empty())
        throw std::logic_error("resident residual not loaded");
    state.check_doc(doc);
    if (!state.source.shape.doc_len(doc))
        return nullptr;
    return state.resident.data() + state.locations[doc].body;
}

size_t residual_store::resident_bytes() const {
    return state_->resident.size();
}

bool residual_store::resident() const {
    return !state_->resident.empty();
}

float residual_store::score_resident(size_t doc,
                                     const query_object* queries,
                                     size_t num_query_tokens) const {
    state_->need_scales();
    const auto* records = resident_document(doc);
    const auto& state = *state_;
    return score_disk_residual_buffer(state.source,
                                      state.source.shape.document_offsets[doc],
                                      state.source.shape.doc_len(doc),
                                      records,
                                      queries,
                                      num_query_tokens,
                                      nullptr,
                                      state.header.residual,
                                      state.kernel);
}

size_t residual_store::bytes_per_token() const {
    return state_->codes_only
               ? state_->token_bytes()
               : kernels::residual_record_bytes(state_->header.padded_dim, state_->header.residual);
}

bool residual_store::scales() const {
    return !state_->codes_only;
}

size_t residual_store::residual_bits() const {
    return state_->header.residual;
}

float residual_store::score_record(size_t doc,
                                   const uint8_t* records,
                                   const query_object* queries,
                                   size_t num_query_tokens,
                                   const kernels::residual_int::query_layout* prepared) const {
    state_->need_scales();
    const auto& state = *state_;
    state.check_doc(doc);
    return score_disk_residual_buffer(state.source,
                                      state.source.shape.document_offsets[doc],
                                      state.source.shape.doc_len(doc),
                                      records,
                                      queries,
                                      num_query_tokens,
                                      nullptr,
                                      state.header.residual,
                                      state.kernel,
                                      prepared);
}

std::vector<io::fetch_extent> residual_store::extents(const std::vector<size_t>& docs) const {
    const auto& state = *state_;
    if (!state.direct)
        throw std::invalid_argument("direct residual reads require enable_direct_reads()");
    const size_t record_bytes = bytes_per_token();
    std::vector<io::fetch_extent> out(docs.size());
    for (size_t i = 0; i < docs.size(); ++i) {
        state.check_doc(docs[i]);
        const size_t count = state.source.shape.doc_len(docs[i]);
        if (!count)
            continue;
        const uint64_t offset = state.locations[docs[i]].body;
        out[i] = io::aligned_extent(offset, count * record_bytes, state.align);
    }
    return out;
}

const io::striped_file& residual_store::direct_file() const {
    if (!state_->direct)
        throw std::invalid_argument("direct residual reads require enable_direct_reads()");
    return state_->direct->view();
}

float residual_store::score_signed(size_t doc,
                                   const uint8_t* record,
                                   const uint8_t* signs,
                                   const query_object* queries,
                                   size_t num_query_tokens,
                                   const kernels::residual_int::query_layout* prepared) const {
    state_->need_scales();
    const auto& state = *state_;
    state.check_doc(doc);
    return score_disk_residual_signed(state.source,
                                      state.source.shape.document_offsets[doc],
                                      state.source.shape.doc_len(doc),
                                      record,
                                      state.source.shape.doc_len(doc) ? signs : nullptr,
                                      queries,
                                      num_query_tokens,
                                      state.header.residual,
                                      state.kernel,
                                      prepared);
}

bool residual_store::score_signed_argmax(size_t doc,
                                         const uint8_t* record,
                                         const uint8_t* signs,
                                         const query_object* queries,
                                         size_t num_query_tokens,
                                         const kernels::residual_int::query_layout* prepared,
                                         int32_t* winner,
                                         float& score) const {
    state_->need_scales();
    const auto& state = *state_;
    const auto kernel = kernels::resolve(state.kernel);
    if (!kernels::residual_has_argmax(kernel))
        return false;
    state.check_doc(doc);
    const size_t count = state.source.shape.doc_len(doc);
    const kernels::residual_document document{count,
                                              state.source.shape.padded_dim,
                                              state.header.residual,
                                              record,
                                              count ? signs : nullptr};
    score = kernels::residual_maxsim_argmax(
        document, queries, num_query_tokens, kernel, prepared, winner);
    return true;
}

std::vector<uint8_t> residual_store::read_document(size_t doc) const {
    state_->check_doc(doc);
    std::vector<uint8_t> records(state_->source.shape.doc_len(doc) * bytes_per_token());
    if (state_->direct && !records.empty()) {
        const uint64_t offset = state_->locations[doc].body,
                       start = offset / kPageBytes * kPageBytes;
        const size_t bytes = align_page(offset - start + records.size());
        void* allocation = nullptr;
        if (posix_memalign(&allocation, kPageBytes, bytes))
            throw std::bad_alloc();
        std::unique_ptr<void, decltype(&std::free)> buffer(allocation, &std::free);
        io::pread_striped(state_->direct->view(), allocation, bytes, start);
        std::memcpy(
            records.data(), static_cast<uint8_t*>(allocation) + offset - start, records.size());
    } else
        state_->read(doc, records.data(), records.size());
    return records;
}

kernels::residual_kernel residual_store::kernel() const {
    return state_->kernel;
}

void residual_store::use_kernel(kernels::residual_kernel kernel) {
    state_->kernel = kernel;
}

void residual_store::use_prefetch(size_t documents) {
    state_->prefetch = documents;
}

size_t residual_store::prefetch() const {
    return state_->prefetch;
}

bool residual_store::prepare_rerank(const query_object* queries,
                                    size_t num_query_tokens,
                                    kernels::residual_int::query_layout& out) const {
    const size_t qbits = kernels::residual_query_bits(state_->kernel);
    if (!qbits)
        return false;
    kernels::residual_int::build_layout(
        queries, num_query_tokens, state_->header.padded_dim, state_->header.residual, out, qbits);
    return true;
}

bool residual_store::prepare_rerank_from(const kernels::residual_int::query_layout& from,
                                         const query_object* queries,
                                         size_t num_query_tokens,
                                         kernels::residual_int::query_layout& out) const {
    const size_t qbits = kernels::residual_query_bits(state_->kernel);
    if (!qbits)
        return false;
    if (from.query_bits != qbits || from.num_query_tokens != num_query_tokens ||
        from.dim != state_->header.padded_dim)
        return prepare_rerank(queries, num_query_tokens, out);
    kernels::residual_int::rebit_layout(from, queries, state_->header.residual, out);
    return true;
}

void residual_store::use_fetch(const io::fetch_config& config) {
    state_->fetch = config;
    state_->align =
        io::direct_align(state_->direct ? state_->direct->view().first_fd() : -1, config.align);
}

const io::fetch_config& residual_store::fetch() const {
    return state_->fetch;
}

namespace {
// Validates the scoring inputs and returns the document's sign bits (dim / 8 bytes per token):
// from sign_codes when given, else from the index's one-bit codes. nullptr for an empty document.
const uint8_t* residual_signs(const tier_source& source,
                              size_t first,
                              size_t count,
                              const uint8_t* records,
                              const query_object* queries,
                              size_t num_query_tokens,
                              const uint8_t* sign_codes) {
    if (first > source.shape.num_tokens || count > source.shape.num_tokens - first || !queries ||
        !num_query_tokens || (count && !records))
        throw std::invalid_argument("invalid disk residual scoring input");
    const size_t dim = source.shape.padded_dim;
    if (!count)
        return nullptr;
    if (sign_codes)
        return sign_codes + first * dim / 8;
    if (source.codes.size() != source.shape.num_tokens * dim / 8)
        throw std::invalid_argument("original sign codes unavailable");
    return reinterpret_cast<const uint8_t*>(source.codes.data()) + first * dim / 8;
}
}  // namespace

namespace {
// The rerank kernels' view of a document.
kernels::residual_document document_of(const tier_source& source,
                                       size_t count,
                                       const uint8_t* records,
                                       const uint8_t* signs,
                                       size_t bits) {
    return {count, source.shape.padded_dim, bits, records, signs};
}
}  // namespace

float score_disk_residual_scalar(const tier_source& source,
                                 size_t first,
                                 size_t count,
                                 const uint8_t* records,
                                 const query_object* queries,
                                 size_t num_query_tokens,
                                 const uint8_t* sign_codes,
                                 size_t bits) {
    return kernels::residual_maxsim_scalar(
        document_of(
            source,
            count,
            records,
            residual_signs(source, first, count, records, queries, num_query_tokens, sign_codes),
            bits),
        queries,
        num_query_tokens);
}

float score_disk_residual_blocked(const tier_source& source,
                                  size_t first,
                                  size_t count,
                                  const uint8_t* records,
                                  const query_object* queries,
                                  size_t num_query_tokens,
                                  const uint8_t* sign_codes,
                                  size_t bits) {
    return kernels::residual_maxsim_blocked(
        document_of(
            source,
            count,
            records,
            residual_signs(source, first, count, records, queries, num_query_tokens, sign_codes),
            bits),
        queries,
        num_query_tokens);
}

float score_disk_residual_signed(const tier_source& source,
                                 size_t first,
                                 size_t count,
                                 const uint8_t* records,
                                 const uint8_t* sign_words,
                                 const query_object* queries,
                                 size_t num_query_tokens,
                                 size_t bits,
                                 kernels::residual_kernel kernel,
                                 const kernels::residual_int::query_layout* prepared) {
    if (first > source.shape.num_tokens || count > source.shape.num_tokens - first || !queries ||
        !num_query_tokens || (count && (!records || !sign_words)))
        throw std::invalid_argument("invalid disk residual scoring input");
    const auto doc = document_of(source, count, records, sign_words, bits);
    return kernels::residual_maxsim(doc, queries, num_query_tokens, kernel, prepared);
}

float score_disk_residual_buffer(const tier_source& source,
                                 size_t first,
                                 size_t count,
                                 const uint8_t* records,
                                 const query_object* queries,
                                 size_t num_query_tokens,
                                 const uint8_t* sign_codes,
                                 size_t bits,
                                 kernels::residual_kernel kernel,
                                 const kernels::residual_int::query_layout* prepared) {
    return kernels::residual_maxsim(
        document_of(
            source,
            count,
            records,
            residual_signs(source, first, count, records, queries, num_query_tokens, sign_codes),
            bits),
        queries,
        num_query_tokens,
        kernel,
        prepared);
}

float residual_store::score(size_t doc,
                            const query_object* queries,
                            size_t num_query_tokens,
                            double& read_ms,
                            double& score_ms) const {
    state_->need_scales();
    state_->check_doc(doc);
    if (!state_->resident.empty()) {  // load_resident(): no read
        const auto start = Clock::now();
        const float result = score_resident(doc, queries, num_query_tokens);
        read_ms = 0;
        score_ms = ms(start, Clock::now());
        return result;
    }
    auto count = state_->source.shape.doc_len(doc);
    std::vector<uint8_t> records(count * bytes_per_token());
    auto start = Clock::now();
    state_->read(doc, records.data(), records.size());
    auto read_end = Clock::now();
    float result = score_disk_residual_buffer(state_->source,
                                              state_->source.shape.document_offsets[doc],
                                              count,
                                              records.data(),
                                              queries,
                                              num_query_tokens,
                                              nullptr,
                                              state_->header.residual,
                                              state_->kernel);
    auto end = Clock::now();
    read_ms = ms(start, read_end);
    score_ms = ms(read_end, end);
    return result;
}
}  // namespace mars::search
