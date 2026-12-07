// The flat tier (see flat_store.hpp): the file format, building, opening and
// validation, and the refinement scoring of records in DRAM or read from SSD.
#include "search/stages/doc_filter/flat_store.hpp"
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include "core/aligned_allocator.hpp"
#include "core/rabitq/fastscan.hpp"
#include "exec/team.hpp"
#include "io/bulk_read.hpp"
#include "io/fetch.hpp"
#include "io/load_steps.hpp"
#include "io/striped_file.hpp"
#include "kernels/refine/one_bit_amx.hpp"
#include "kernels/refine/one_bit_avx512.hpp"
#include "kernels/refine/one_bit_avx512bw.hpp"
#include "kernels/refine/one_bit_vnni.hpp"
#include "kernels/refine/refine_tables.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/one_bit_index.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::search {
namespace {
constexpr uint64_t kPageBytes = 4096;
// The magic of formats v3 and v4 (identities are block_hash values). This reader takes v4 files
// of the build's layout only: 8-token records, no scales.
constexpr char kMagic[8] = {'C', 'H', 'F', 'L', 'A', 'T', '0', '3'};

uint64_t align_page(uint64_t n) {
    return (n + kPageBytes - 1) / kPageBytes * kPageBytes;
}

// The header, in page 0, with native little-endian fields (index_identity defines the hashes).
// The record offset table starts at page 1.
struct header {
    char magic[8];
    uint64_t version = 4, num_tokens = 0, dim = 0, padded_dim = 0, num_docs = 0, signs = 0,
             mapping = 0, rotation = 0;
    uint64_t stride = 0, records_begin = 0, file_end = 0, ivf_identity = 0;
    // The record format: token-major sign codes (stride bytes per token, as the index stores
    // them) for ceil(len / 8) x 8 tokens, padding zero (block 8), and no factors: the refinement
    // uses 1 (factor format 2, none; feature bit 4).
    uint64_t block = 8;
    uint64_t scales = 2, required_features = 4;
};

void check_header(const header& stored_header) {
    if (std::memcmp(stored_header.magic, kMagic, 8) || stored_header.version != 4 ||
        stored_header.block != 8 || stored_header.scales != 2 ||
        stored_header.required_features != 4)
        throw std::runtime_error(
            "expected a disk flat file of 8-token records without factors (format v4): rebuild "
            "the index with mars_build");
}

static_assert(sizeof(header) <= kPageBytes);

struct file {
    int fd;

    file(const std::string& path, int flags) : fd(open(path.c_str(), flags, 0644)) {
        if (fd < 0)
            throw std::system_error(errno, std::generic_category(), path);
    }

    ~file() { close(fd); }
};

void write_at(int fd, const void* data, size_t bytes, uint64_t offset) {
    auto* p = static_cast<const char*>(data);
    while (bytes) {
        auto n = pwrite(fd, p, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("disk flat write failed");
        p += n;
        bytes -= size_t(n);
        offset += uint64_t(n);
    }
}

size_t blocks_of(size_t tokens) {
    return (tokens + 31) / 32;
}

// Bytes of a record of `tokens`: its sign codes, padded to 8 tokens.
size_t record_size(const header& stored_header, size_t tokens) {
    return (tokens + 7) / 8 * 8 * stored_header.stride;
}

// Record view for the refinement kernel: blocks start at the document's first token.
struct record_view {
    const uint8_t* codes;
    const float* scales;
    size_t stride;

    const uint8_t* batch_codes(size_t b) const { return codes + b * 32 * stride; }

    const float* factors() const { return scales; }
};

// Writes doc's record into `out`, which must be zeroed (the record's padding).
void encode(const tier_source& source, size_t doc, uint8_t* out) {
    const size_t stride = source.shape.padded_dim / 8,
                 first = size_t(source.shape.document_offsets[doc]);
    std::memcpy(out,
                reinterpret_cast<const uint8_t*>(source.codes.data() + first * stride),
                source.shape.doc_len(doc) * stride);
}
}  // namespace

io::byte_buffer flat_image(const tier_source& source,
                           const std::vector<uint32_t>& order,
                           const std::array<uint64_t, 7>& id,
                           uint64_t ivf_identity) {
    header stored_header;
    std::memcpy(stored_header.magic, kMagic, 8);
    stored_header.num_tokens = id[0];
    stored_header.dim = id[1];
    stored_header.padded_dim = id[2];
    stored_header.num_docs = id[3];
    stored_header.signs = id[4];
    stored_header.mapping = id[5];
    stored_header.rotation = id[6];
    stored_header.stride = source.shape.padded_dim / 8;
    stored_header.ivf_identity = ivf_identity;
    stored_header.records_begin =
        align_page(kPageBytes + stored_header.num_docs * sizeof(uint64_t));
    if (order.size() != stored_header.num_docs)
        throw std::invalid_argument("disk flat placement must list every document");
    std::vector<bool> seen(stored_header.num_docs, false);
    for (uint32_t doc : order) {
        if (doc >= stored_header.num_docs || seen[doc])
            throw std::invalid_argument("disk flat placement is not a permutation");
        seen[doc] = true;
    }
    // Records in file order. A record of up to a page that would cross a page boundary moves to
    // the next page. Empty documents get no record (offset 0).
    std::vector<uint64_t> offsets(stored_header.num_docs, 0);
    uint64_t position = stored_header.records_begin;
    for (uint32_t doc : order) {
        const size_t bytes = record_size(stored_header, source.shape.doc_len(doc));
        if (!bytes)
            continue;
        if (bytes <= kPageBytes && position / kPageBytes != (position + bytes - 1) / kPageBytes)
            position = align_page(position);
        offsets[doc] = position;
        position += bytes;
    }
    stored_header.file_end = align_page(position);
    io::byte_buffer image(stored_header.file_end);
    uint8_t* out = image.data();
    const size_t pages = stored_header.file_end / kPageBytes;
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < pages; ++p)
        std::memset(out + p * kPageBytes, 0, kPageBytes);
    std::memcpy(out, &stored_header, sizeof(stored_header));
    std::memcpy(out + kPageBytes, offsets.data(), offsets.size() * sizeof(uint64_t));
#pragma omp parallel for schedule(dynamic, 4096)
    for (size_t doc = 0; doc < stored_header.num_docs; ++doc)
        if (offsets[doc])
            encode(source, doc, out + offsets[doc]);
    return image;
}

void build_disk_flat(const one_bit_index& index,
                     const std::string& output,
                     const exec::team& team,
                     const std::vector<uint32_t>* order) {
    if (std::filesystem::exists(output) || std::filesystem::exists(output + ".partial"))
        throw std::runtime_error("refusing to overwrite disk flat artifact");
    // Zero when the index has no complete IVF (then the flat file cannot vouch for one).
    uint64_t ivf_identity = 0;
    try {
        ivf_identity = storage::ivf_fingerprint(index, team);
    } catch (const std::invalid_argument&) {
    }
    const tier_source source(index);
    std::vector<uint32_t> sequence(source.shape.num_docs);
    if (order)
        sequence = *order;
    else
        std::iota(sequence.begin(), sequence.end(), 0u);
    const auto image = flat_image(source, sequence, index_identity(source, team), ivf_identity);
    const auto partial = output + ".partial";
    {
        file out(partial, O_WRONLY | O_CREAT | O_EXCL);
        write_at(out.fd, image.data(), image.size(), 0);
        if (fsync(out.fd))
            throw std::system_error(errno, std::generic_category(), "fsync disk flat");
    }
    std::filesystem::rename(partial, output);
}

struct flat_store::impl {
    tier_source source;  // refers to the searcher's (or a test's) shape and rotation
    header stored_header;
    std::vector<uint64_t> offsets;
    // The O_DIRECT tier file: one file, or its stripes (io/striped_file.hpp).
    std::unique_ptr<io::striped_handle> direct;
    std::string path;
    io::byte_buffer resident;  // the whole file after load_resident()
    io::fetch_config fetch;
    // O_DIRECT read granularity; use_fetch resolves it on the descriptor.
    size_t align = kPageBytes;
    kernels::refine_kernel refine = kernels::refine_kernel::kFastScan;
    static constexpr size_t kRefineQueryBits = kernels::kernel_plan::kRefineQueryBits;
    // use_refine: records in DRAM are prefetched this many candidates ahead.
    size_t refine_prefetch = 0;
    // The documents with a record, sorted by record offset (page_mates), built once.
    mutable std::once_flag by_offset_once;
    mutable std::vector<uint32_t> by_offset;

    impl(const std::string& file_path,
         const tier_source& source,
         const exec::team& team,
         verify mode)
        : source(source), path(file_path) {
        io::striped_handle in(path, O_RDONLY);
        io::pread_striped(in.view(), &stored_header, sizeof(stored_header), 0);
        check_header(stored_header);
        const auto id = mode == verify::kFull ? index_identity(source, team)
                                              : index_shape_identity(source, team);
        if (stored_header.num_tokens != id[0] || stored_header.dim != id[1] ||
            stored_header.padded_dim != id[2] || stored_header.num_docs != id[3] ||
            (mode == verify::kFull && stored_header.signs != id[4]) ||
            stored_header.mapping != id[5] || stored_header.rotation != id[6] ||
            stored_header.stride != source.shape.padded_dim / 8)
            throw std::runtime_error("disk flat store/index identity mismatch");
        // Stripes may pad their last unit, so only an unstriped file must match exactly.
        if (in.size() < stored_header.file_end || stored_header.file_end % kPageBytes ||
            (!in.view().striped() && in.size() != stored_header.file_end))
            throw std::runtime_error("disk flat file length mismatch");
        offsets.resize(stored_header.num_docs);
        io::pread_striped(in.view(), offsets.data(), offsets.size() * sizeof(uint64_t), kPageBytes);
        for (size_t doc = 0; doc < stored_header.num_docs; ++doc) {
            const size_t bytes = record_size(stored_header, source.shape.doc_len(doc));
            if (!bytes)
                continue;
            if (offsets[doc] < stored_header.records_begin ||
                offsets[doc] > stored_header.file_end ||
                bytes > stored_header.file_end - offsets[doc])
                throw std::runtime_error("disk flat record extent exceeds file");
        }
#ifdef O_DIRECT
        direct = std::make_unique<io::striped_handle>(path, O_RDONLY | O_DIRECT);
#else
        throw std::runtime_error("O_DIRECT unavailable");
#endif
    }

    void check(size_t doc) const {
        if (doc >= stored_header.num_docs)
            throw std::out_of_range("disk flat document");
    }
};

flat_store::flat_store(const std::string& path,
                       const tier_source& source,
                       const exec::team& team,
                       verify mode)
    : state_(std::make_unique<impl>(path, source, team, mode)) {}

uint64_t flat_store::signs_identity() const {
    return state_->stored_header.signs;
}

void flat_store::load_resident(const exec::team& team) {
    auto& state = *state_;
    if (!state.resident.empty())
        return;
    io::load_timer step("flat.read", state.stored_header.file_end);
    io::byte_buffer bytes(state.stored_header.file_end);
    io::bulk_read(state.path, 0, bytes.data(), bytes.size(), team);
    state.resident = std::move(bytes);
}

bool flat_store::resident() const {
    return !state_->resident.empty();
}

const uint8_t* flat_store::resident_record(size_t doc) const {
    const auto& state = *state_;
    state.check(doc);
    if (state.resident.empty())
        throw std::logic_error("disk flat file is not resident");
    return record_size(state.stored_header, state.source.shape.doc_len(doc))
               ? state.resident.data() + state.offsets[doc]
               : nullptr;
}

bool flat_store::reads() const {
    return state_->resident.empty();
}

size_t flat_store::resident_bytes() const {
    return state_->resident.size();
}

uint64_t flat_store::ivf_identity() const {
    return state_->stored_header.ivf_identity;
}

flat_store::~flat_store() = default;

void flat_store::use_fetch(const io::fetch_config& config) {
    state_->fetch = config;
    state_->align =
        io::direct_align(state_->direct ? state_->direct->view().first_fd() : -1, config.align);
}

const io::fetch_config& flat_store::fetch() const {
    return state_->fetch;
}

void flat_store::use_refine(kernels::refine_kernel kernel, size_t prefetch) {
    state_->refine_prefetch = prefetch;
    if (kernel == kernels::refine_kernel::kAmx && !kernels::residual_amx_available())
        throw std::invalid_argument("refine kernel amx: AMX-INT8 is not available on this CPU");
    if (kernel == kernels::refine_kernel::kVnni && !kernels::residual_vnni_available())
        throw std::invalid_argument(
            "refine kernel vnni: AVX-512 VNNI is not available on this CPU");
    state_->refine = kernel;
}

size_t flat_store::record_bytes(size_t doc) const {
    state_->check(doc);
    return record_size(state_->stored_header, state_->source.shape.doc_len(doc));
}

float flat_store::score_record(size_t doc,
                               const uint8_t* record,
                               const kernels::refine_tables& tables,
                               const query_object* queries,
                               size_t num_query_tokens) const {
    const auto& state = *state_;
    state.check(doc);
    const size_t tokens = state.source.shape.doc_len(doc);
    if (!tokens)
        return -std::numeric_limits<float>::infinity();
    if (!record)
        throw std::invalid_argument("missing disk flat record");
    // The records hold no factors: null factors select the AMX and VNNI kernels' constant-factor
    // path (integer maxima, the same scores as factors of 1).
    // AMX: document tokens as tile rows, straight from the token-major record.
    if (tables.amx)
        return kernels::one_bit_maxsim_amx(
            tables.rows, reinterpret_cast<const uint64_t*>(record), nullptr, tokens);
    // VNNI and AVX-512 BW: the AMX kernel's scores.
    if (tables.vnni)
        return kernels::one_bit_maxsim_vnni(tables.rows, record, nullptr, tokens);
    if (tables.avx512bw)
        return kernels::one_bit_maxsim_avx512bw(tables.rows, record, nullptr, tokens);
    if (tables.luts.size() != num_query_tokens)
        throw std::invalid_argument("refine tables do not match the query");
    // The FastScan table kernels: the record packed into 32-token blocks, factors 1 (0 past the
    // tokens).
    const size_t stride = state.stored_header.stride, blocks = blocks_of(tokens);
    thread_local aligned_vector_64<uint8_t> packed;
    thread_local std::vector<float> factors;
    packed.assign(blocks * 32 * stride, 0);
    factors.assign(blocks * 32, 0.0f);
    std::fill(factors.begin(), factors.begin() + long(tokens), 1.0f);
    for (size_t b = 0; b < blocks; ++b)
        rabitq::fastscan::pack_codes(state.source.shape.padded_dim,
                                     record + b * 32 * stride,
                                     std::min<size_t>(32, tokens - b * 32),
                                     packed.data() + b * 32 * stride);
    const record_view view{packed.data(), factors.data(), stride};
    return kernels::score_documents_1bit8(
        view, state.source.shape.padded_dim, tables.luts, queries, num_query_tokens, 0, tokens);
}

void flat_store::unpack_signs(size_t doc, const uint8_t* record, uint8_t* output) const {
    const auto& state = *state_;
    state.check(doc);
    const size_t tokens = state.source.shape.doc_len(doc);
    if (!tokens)
        return;
    std::memcpy(output, record, tokens * state.stored_header.stride);
}

const io::striped_file& flat_store::direct_file() const {
    return state_->direct->view();
}

std::vector<size_t> flat_store::page_mates(const std::vector<size_t>& docs) const {
    const auto& state = *state_;
    if (state.offsets.empty())
        throw std::logic_error("page_mates needs the disk flat layout");
    std::call_once(state.by_offset_once, [&] {
        for (size_t d = 0; d < state.stored_header.num_docs; ++d)
            if (record_size(state.stored_header, state.source.shape.doc_len(d)))
                state.by_offset.push_back(uint32_t(d));
        std::sort(state.by_offset.begin(), state.by_offset.end(), [&](uint32_t a, uint32_t b) {
            return state.offsets[a] < state.offsets[b];
        });
    });
    // The pages read: the documents' record pages as merged intervals [first, last], as the reads
    // coalesce them at gap 0.
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(docs.size());
    for (size_t d : docs) {
        state.check(d);
        const size_t b = record_size(state.stored_header, state.source.shape.doc_len(d));
        if (!b)
            continue;
        spans.push_back({state.offsets[d] / kPageBytes, (state.offsets[d] + b - 1) / kPageBytes});
    }
    auto merge = [](std::vector<std::pair<uint64_t, uint64_t>>& v) {
        std::sort(v.begin(), v.end());
        std::vector<std::pair<uint64_t, uint64_t>> m;
        for (const auto& sp : v) {
            if (!m.empty() && sp.first <= m.back().second + 1)
                m.back().second = std::max(m.back().second, sp.second);
            else
                m.push_back(sp);
        }
        v = std::move(m);
    };
    merge(spans);
    const auto& merged = spans;
    std::vector<size_t> asked(docs);
    std::sort(asked.begin(), asked.end());
    std::vector<size_t> out;
    for (const auto& [first, last] : merged) {
        // Records that start in pages [first, last] and also end within them, so are wholly read.
        auto it =
            std::lower_bound(state.by_offset.begin(),
                             state.by_offset.end(),
                             first * kPageBytes,
                             [&](uint32_t d, uint64_t off) { return state.offsets[d] < off; });
        for (; it != state.by_offset.end() && state.offsets[*it] < (last + 1) * kPageBytes; ++it) {
            const size_t d = *it,
                         b = record_size(state.stored_header, state.source.shape.doc_len(d));
            if ((state.offsets[d] + b - 1) / kPageBytes > last)
                continue;
            if (!std::binary_search(asked.begin(), asked.end(), d))
                out.push_back(d);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<io::fetch_extent> flat_store::extents(const std::vector<size_t>& docs) const {
    const auto& state = *state_;
    std::vector<io::fetch_extent> out(docs.size());
    for (size_t i = 0; i < docs.size(); ++i) {
        state.check(docs[i]);
        const size_t bytes = record_size(state.stored_header, state.source.shape.doc_len(docs[i]));
        if (!bytes)
            continue;
        out[i] = io::aligned_extent(state.offsets[docs[i]], bytes, state.align);
    }
    return out;
}

void flat_store::prepare_refine(const query_object* queries,
                                size_t num_query_tokens,
                                kernels::refine_tables& out) const {
    const auto& state = *state_;
    if (state.refine == kernels::refine_kernel::kFastScan)
        return kernels::prepare_lut_tables(
            queries, num_query_tokens, state.source.shape.padded_dim, impl::kRefineQueryBits, out);
    // AMX, VNNI and AVX-512 BW: the query as rows against the records' tokens, in one quantization
    // and layout, so the scores are the same.
    out.bits = impl::kRefineQueryBits;
    out.luts.clear();
    out.amx = out.has_rows = state.refine == kernels::refine_kernel::kAmx;
    out.vnni = state.refine == kernels::refine_kernel::kVnni;
    out.avx512bw = state.refine == kernels::refine_kernel::kAvx512bw;
    kernels::residual_int::build_layout(queries,
                                        num_query_tokens,
                                        state.source.shape.padded_dim,
                                        0,
                                        out.rows,
                                        impl::kRefineQueryBits);
}

flat_store::fetch_result flat_store::fetch_and_score(const exec::team& team,
                                                     const std::vector<size_t>& docs,
                                                     const kernels::refine_tables& tables,
                                                     const query_object* queries,
                                                     size_t num_query_tokens,
                                                     bool overlap,
                                                     io::fetch_slot slot,
                                                     const scored_consumer* scored) const {
    const auto& state = *state_;
    const size_t n = docs.size();
    const auto items = extents(docs);
    fetch_result result;
    result.scores.resize(n);
    const auto score = [this, &tables, queries, num_query_tokens](size_t doc,
                                                                  const uint8_t* record) {
        return score_record(doc, record, tables, queries, num_query_tokens);
    };
    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point t) {
        return std::chrono::duration<double, std::milli>(clock::now() - t).count();
    };
    if (!state.resident.empty()) {
        // In DRAM: no reads; records point into the loaded file.
        const auto started = clock::now();
        result.records.assign(n, nullptr);
        for (size_t i = 0; i < n; ++i)
            if (items[i].bytes)
                result.records[i] = state.resident.data() + state.offsets[docs[i]];
        const size_t ahead = state.refine_prefetch;
        team.for_each(
            n,
            [&](size_t i, size_t worker) {
                // Prefetch the record `ahead` candidates on into L2 and outer levels
                // (_MM_HINT_T1), one hint per 64-byte line.
                if (ahead && i + ahead < n && result.records[i + ahead]) {
                    const auto* p = reinterpret_cast<const char*>(result.records[i + ahead]);
                    const size_t bytes = record_size(state.stored_header,
                                                     state.source.shape.doc_len(docs[i + ahead]));
                    for (size_t b = 0; b < bytes; b += 64)
                        _mm_prefetch(p + b, _MM_HINT_T1);
                }
                result.scores[i] = score(docs[i], result.records[i]);
                if (scored)
                    (*scored)(i, result.scores[i], result.records[i], worker);
            },
            4);
        result.metrics.compute_ms = result.metrics.span_ms = ms_since(started);
        return result;
    }
    io::fetch_timing timing;
    fetch_batch(
        team,
        state.direct->view(),
        items,
        slot,
        state.fetch,
        overlap,
        [&](size_t i, const uint8_t* record, size_t worker) {
            result.scores[i] = score(docs[i], record);
            if (scored)
                (*scored)(i, result.scores[i], record, worker);
        },
        &timing,
        scored ? nullptr : &result.records);
    result.metrics = {timing.fetch_ms,
                      timing.compute_ms,
                      timing.span_ms,
                      timing.reads,
                      timing.bytes,
                      timing.blocked_ms};
    return result;
}
}  // namespace mars::search
