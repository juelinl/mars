// The persisted IVF (storage/persisted_ivf.hpp): the file format, writing its image, and the
// resident and partition backends.
#include "storage/persisted_ivf.hpp"
#include <fcntl.h>
#include <immintrin.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include "exec/team.hpp"
#include "io/bulk_read.hpp"
#include "io/load_steps.hpp"
#include "io/striped_file.hpp"
#include "storage/block_hash.hpp"

namespace mars::storage {
namespace {
constexpr uint64_t kPage = 4096;
// The file's magic; its identity is the block_hash fingerprint of the index (fingerprint below).
constexpr char kMagic[8] = {'C', 'H', 'I', 'V', 'F', '0', '0', '3'};

// The header, 128 bytes; the leaf table follows it, then the payloads from data_begin (page
// aligned) to `bytes`, the file's length. Version 5 is the only one read or written. Its format
// fields are fixed: factors 2 (none stored), ids 0 (int32), placement 1 (page-aligned), and
// required_features 4 (no factors). Earlier engines also wrote versions 3 and 4 and other
// formats (fp32 or fp16 factors, delta-coded IDs); this reader refuses them.
struct file_header {
    char magic_bytes[8]{};
    uint64_t version = 5, num_tokens = 0, dim = 0, padded_dim = 0, num_docs = 0, num_leaves = 0,
             identity = 0;
    uint64_t data_begin = 0, bytes = 0, table_crc = 0;
    uint64_t factors = 2, ids = 0, placement = 1, required_features = 4;
    uint64_t header_crc = 0;
};

// One leaf in the table: payload offset in the file, token count (low 32 bits) and payload
// bytes (high 32 bits), payload CRC.
struct leaf_entry {
    uint64_t offset = 0, tokens = 0, crc = 0;
};

static_assert(sizeof(file_header) == 128 && sizeof(leaf_entry) == 24);
constexpr uint64_t kVersion = 5;

uint64_t aligned(uint64_t value) {
    if (value > uint64_t(std::numeric_limits<int64_t>::max()) - kPage)
        throw std::overflow_error("IVF offset overflow");
    return (value + kPage - 1) / kPage * kPage;
}

// 4 KiB pages a payload of `bytes` at `offset` touches.
uint64_t pages_touched(uint64_t offset, uint64_t bytes) {
    return (offset % kPage + bytes + kPage - 1) / kPage;
}

// CRC-32C with the SSE4.2 crc32 instruction (8 bytes per step, then the tail bytes), from 0 and
// not inverted.
uint64_t crc(const void* data, size_t bytes) {
    auto input = static_cast<const uint8_t*>(data);
    uint64_t value = 0;
    while (bytes >= 8) {
        uint64_t word;
        std::memcpy(&word, input, 8);
        value = _mm_crc32_u64(value, word);
        input += 8;
        bytes -= 8;
    }
    while (bytes--) {
        value = _mm_crc32_u8(uint32_t(value), *input++);
    }
    return value;
}

// Parses and checks the header at the start of `raw` (128 bytes).
file_header parse_header(const uint8_t* raw) {
    file_header header;
    std::memcpy(&header, raw, sizeof(header));
    if (std::memcmp(header.magic_bytes, kMagic, 8) ||
        header.header_crc != crc(&header, offsetof(file_header, header_crc)))
        throw std::runtime_error("invalid persisted IVF header");
    const file_header fixed;
    if (header.version != kVersion || header.factors != fixed.factors || header.ids != fixed.ids ||
        header.placement != fixed.placement || header.required_features != fixed.required_features)
        throw std::runtime_error(
            "persisted IVF in a format this engine does not read (rebuild the index with mars_build)");
    return header;
}

// The payload bytes of a leaf of n tokens: padded tokens x (code stride + 4 ID bytes).
uint64_t payload_size(uint64_t tokens, uint64_t stride) {
    if (tokens > uint64_t(std::numeric_limits<int>::max()) || stride > 128)
        throw std::runtime_error("IVF leaf size/dimension out of range");
    return ((tokens + 31) / 32) * 32 * (stride + sizeof(doc_id_t));
}

// The IVF's identity: the source's arrays and its rotation (the image of each basis vector),
// hashed. Throws unless the source is complete and consistent.
uint64_t fingerprint(const ivf_source& source, const exec::team& team) {
    if (!source.has_ivf || !source.rotate || !source.num_tokens || !source.dim ||
        source.dim > source.padded_dim || source.padded_dim % 64 || source.padded_dim > 1024 ||
        source.codes.size() != source.num_tokens * (source.padded_dim / 8) ||
        source.factors.size() != source.num_tokens ||
        source.token_documents.size() != source.num_tokens ||
        source.document_offsets.size() != source.num_docs + 1 ||
        source.document_offsets.front() != 0 ||
        size_t(source.document_offsets.back()) != source.num_tokens ||
        source.inverted_lists.size() != source.num_tokens ||
        source.leaf_offsets.size() != source.num_leaves + 1 || source.leaf_offsets.front() != 0 ||
        source.leaf_offsets.back() != source.num_tokens)
        throw std::invalid_argument(
            "IVF identity requires original codes, scales and complete mappings");
    // Each array's block_hash, chained.
    uint64_t hash = 14695981039346656037ULL;
    auto append = [&](const void* data, size_t bytes) {
        const uint64_t part = block_hash(data, bytes, team);
        hash = fnv1a(&part, sizeof(part), hash);
    };
    auto append_all = [&](auto span) {
        append(span.data(), span.size_bytes());
    };
    append_all(source.codes);
    append_all(source.factors);
    append_all(source.document_offsets);
    append_all(source.token_documents);
    append_all(source.inverted_lists);
    append_all(source.leaf_offsets);
    std::vector<float> basis(source.dim), rotated(source.padded_dim);
    for (size_t i = 0; i < source.dim; ++i) {
        basis[i] = 1;
        source.rotate(basis.data(), rotated.data());
        basis[i] = 0;
        append(rotated.data(), rotated.size() * 4);
    }
    return hash;
}

// Checks a leaf view: document IDs in range and ascending.
void validate_view(const ivf_leaf_view& view, size_t docs) {
    if (const doc_id_t* ids = view.doc_ids())
        for (size_t i = 0; i < view.tokens; ++i)
            if (ids[i] < 0 || size_t(ids[i]) >= docs || (i && ids[i] < ids[i - 1]))
                throw std::runtime_error("invalid IVF document IDs");
}
}  // namespace

uint64_t ivf_payload_bytes(uint64_t tokens, uint64_t stride) {
    return payload_size(tokens, stride);
}

void validate_ivf_leaf(const ivf_leaf_buffer& buffer,
                       uint64_t tokens,
                       uint64_t stride,
                       uint64_t docs) {
    if (buffer.tokens != tokens || buffer.padded_tokens != (buffer.tokens + 31) / 32 * 32 ||
        buffer.code_stride != stride || buffer.bytes.size() != payload_size(tokens, stride))
        throw std::runtime_error("IVF producer layout mismatch");
    validate_view(buffer.view(), docs);
}

io::byte_buffer persisted_ivf_image(const ivf_image_source& src,
                                    const std::vector<uint32_t>& order) {
    const uint64_t leaves = src.num_leaves;
    if (src.tokens.size() != leaves || !src.payload)
        throw std::invalid_argument("IVF image source incomplete");
    if (order.size() != leaves)
        throw std::invalid_argument("IVF order must list every leaf");
    std::vector<bool> seen(leaves, false);
    for (uint32_t leaf : order) {
        if (leaf >= leaves || seen[leaf])
            throw std::invalid_argument("IVF order is not a permutation");
        seen[leaf] = true;
    }
    const uint64_t stride = src.padded_dim / 8;
    const auto& tokens = src.tokens;
    file_header header;
    std::memcpy(header.magic_bytes, kMagic, 8);
    header.num_tokens = src.num_tokens;
    header.dim = src.dim;
    header.padded_dim = src.padded_dim;
    header.num_docs = src.num_docs;
    header.num_leaves = leaves;
    header.identity = src.identity;
    if (leaves >
        (uint64_t(std::numeric_limits<int64_t>::max()) - sizeof(header)) / sizeof(leaf_entry))
        throw std::overflow_error("IVF metadata overflow");
    header.data_begin = aligned(sizeof(header) + leaves * sizeof(leaf_entry));
    // The offsets first (page-aligned placement pads, so the data region may grow).
    std::vector<leaf_entry> table(leaves);
    std::vector<uint64_t> sizes(leaves);
    uint64_t next = header.data_begin;
    for (uint32_t leaf : order) {
        const uint64_t size = tokens[leaf] ? payload_size(tokens[leaf], stride) : 0;
        if (tokens[leaf] > 0xffffffff || size > 0xffffffff)
            throw std::runtime_error("IVF leaf too large");
        if (size && next % kPage && pages_touched(next, size) > (size + kPage - 1) / kPage)
            next = aligned(next);
        table[leaf].offset = next;
        table[leaf].tokens = tokens[leaf] | size << 32;
        sizes[leaf] = size;
        next += size;
    }
    header.bytes = aligned(next);
    io::byte_buffer image(header.bytes);
    uint8_t* out = image.data();
    const size_t pages = header.bytes / kPage;
#pragma omp parallel for schedule(static)
    for (size_t page = 0; page < pages; ++page)
        std::memset(out + page * kPage, 0, kPage);
    std::exception_ptr error;
#pragma omp parallel
    {
        ivf_leaf_buffer scratch;
#pragma omp for schedule(dynamic, 1024)
        for (size_t leaf = 0; leaf < leaves; ++leaf) {
            if (!sizes[leaf])
                continue;
            try {
                uint8_t* dst = out + table[leaf].offset;
                std::memcpy(dst, src.payload(leaf, scratch), sizes[leaf]);
                table[leaf].crc = crc(dst, sizes[leaf]);
            } catch (...) {
#pragma omp critical
                if (!error)
                    error = std::current_exception();
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    header.table_crc = crc(table.data(), table.size() * sizeof(leaf_entry));
    header.header_crc = crc(&header, offsetof(file_header, header_crc));
    std::memcpy(out, &header, sizeof(header));
    std::memcpy(out + sizeof(header), table.data(), table.size() * sizeof(leaf_entry));
    return image;
}

struct persisted_ivf::impl {
    io::striped_handle meta,
        extent;  // buffered (metadata) and partition (O_DIRECT) reads: one file, or its stripes
    file_header header;
    std::vector<leaf_entry> entries;  // `tokens` holds the token count only (sizes in `bytes`)
    // Per leaf: payload bytes, and when resident, the payload's offset in `resident` (leaves
    // packed back to back, without the file's page padding).
    std::vector<uint64_t> bytes, mem;
    ivf_backend backend;
    std::string path_;
    bool direct_, active = false;
    io::byte_buffer resident;

    impl(const std::string& path,
         const ivf_source& index,
         ivf_backend mode,
         const exec::team& team,
         bool direct,
         bool defer,
         const uint64_t* expected)
        : backend(mode), path_(path), direct_(direct) {
        meta = io::striped_handle(path, O_RDONLY);
        try {
            std::array<uint8_t, sizeof(file_header)> raw{};
            io::pread_striped(meta.view(), raw.data(), raw.size(), 0);
            header = parse_header(raw.data());
            if (header.num_tokens != index.num_tokens || header.dim != index.dim ||
                header.padded_dim != index.padded_dim || header.num_docs != index.num_docs ||
                header.num_leaves != index.num_leaves ||
                header.identity != (expected ? *expected : fingerprint(index, team)))
                throw std::runtime_error("persisted IVF/index identity mismatch");
            if (header.bytes != meta.size() || header.bytes % kPage ||
                header.data_begin !=
                    aligned(sizeof(file_header) + header.num_leaves * sizeof(leaf_entry)) ||
                header.data_begin > header.bytes)
                throw std::runtime_error("invalid IVF file length/metadata");
            entries.resize(header.num_leaves);
            io::pread_striped(meta.view(),
                              entries.data(),
                              entries.size() * sizeof(leaf_entry),
                              sizeof(file_header));
            if (header.table_crc != crc(entries.data(), entries.size() * sizeof(leaf_entry)))
                throw std::runtime_error("IVF metadata checksum");
            const uint64_t stride = header.padded_dim / 8;
            bytes.resize(entries.size());
            for (size_t leaf = 0; leaf < entries.size(); ++leaf) {
                auto& entry = entries[leaf];
                bytes[leaf] = entry.tokens >> 32;
                entry.tokens &= 0xffffffff;
                if (bytes[leaf] != (entry.tokens ? payload_size(entry.tokens, stride) : 0))
                    throw std::runtime_error("invalid IVF leaf size");
            }
            uint64_t next = header.data_begin, total = 0;
            // A bundle index has no inverted lists: the file's own counts (checksummed, and
            // identity-matched) must then cover exactly n tokens.
            const bool lists = index.leaf_offsets.size() == index.num_leaves + 1;
            // Leaves may be stored in any order, and their extents must tile the data region,
            // except for padding of less than a page before a leaf that starts a page.
            std::vector<uint32_t> by_offset(entries.size());
            std::iota(by_offset.begin(), by_offset.end(), 0u);
            // An empty leaf shares its offset with the leaf stored after it: empty first.
            std::sort(by_offset.begin(), by_offset.end(), [&](uint32_t left, uint32_t right) {
                if (entries[left].offset != entries[right].offset)
                    return entries[left].offset < entries[right].offset;
                if ((entries[left].tokens == 0) != (entries[right].tokens == 0))
                    return entries[left].tokens == 0;
                return left < right;
            });
            for (uint32_t leaf : by_offset) {
                auto& entry = entries[leaf];
                const auto tokens = lists ? index.leaf_offsets[leaf + 1] - index.leaf_offsets[leaf]
                                          : size_t(entry.tokens);
                if (entry.tokens != tokens ||
                    (entry.offset != next &&
                     !(entry.tokens && entry.offset > next && entry.offset == aligned(next))))
                    throw std::runtime_error("invalid IVF leaf extent");
                next = entry.offset;
                total += tokens;
                auto size = bytes[leaf];
                if (next > header.bytes || size > header.bytes - next)
                    throw std::runtime_error("IVF leaf exceeds file");
                next += size;
            }
            if (aligned(next) != header.bytes)
                throw std::runtime_error("IVF noncanonical length");
            if (total != index.num_tokens)
                throw std::runtime_error("IVF leaf counts do not cover the index");
            if (!defer)
                activate(team);
        } catch (...) {
            meta = io::striped_handle();
            throw;
        }
    }

    void activate(const exec::team& team) {
        if (active)
            return;
        if (backend == ivf_backend::kPartition) {
            extent = io::striped_handle(path_, O_RDONLY | (direct_ ? O_DIRECT : 0));
        } else if (backend == ivf_backend::kResident) {
            // The leaves are copied back to back into `resident`, reading the data region in
            // chunks of whole leaves, so the load peak is the resident IVF plus one chunk.
            mem.resize(entries.size());
            uint64_t total = 0;
            for (size_t leaf = 0; leaf < entries.size(); ++leaf) {
                mem[leaf] = total;
                total += bytes[leaf];
            }
            resident = io::byte_buffer(total);
            std::exception_ptr error;
            std::mutex error_mutex;
            // Checks leaf c (its stored bytes at `stored`) and copies it into `resident`, once,
            // before any view is handed out.
            auto check = [&](size_t leaf, const uint8_t* stored) {
                try {
                    const auto& entry = entries[leaf];
                    if (crc(stored, bytes[leaf]) != entry.crc)
                        throw std::runtime_error("IVF resident checksum mismatch");
                    std::memcpy(resident.data() + mem[leaf], stored, bytes[leaf]);
                    validate_view({resident.data() + mem[leaf],
                                   size_t(entry.tokens),
                                   (size_t(entry.tokens) + 31) / 32 * 32,
                                   size_t(header.padded_dim / 8)},
                                  header.num_docs);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!error)
                        error = std::current_exception();
                }
            };
            // Non-empty leaves in file order, cut into chunks [first, last) of at least one
            // leaf and at most kChunk bytes of file (padding between leaves included).
            constexpr uint64_t kChunk = uint64_t(4) << 30;
            std::vector<uint32_t> order;
            order.reserve(entries.size());
            for (size_t leaf = 0; leaf < entries.size(); ++leaf)
                if (entries[leaf].tokens)
                    order.push_back(uint32_t(leaf));
            std::sort(order.begin(), order.end(), [&](uint32_t left, uint32_t right) {
                return entries[left].offset < entries[right].offset;
            });
            std::vector<size_t> cuts{0};
            uint64_t widest = 0;
            for (size_t i = 0, first = 0; i < order.size(); ++i) {
                const uint64_t end = entries[order[i]].offset + bytes[order[i]];
                const bool last = i + 1 == order.size();
                if (last || entries[order[i + 1]].offset + bytes[order[i + 1]] -
                                    entries[order[first]].offset >
                                kChunk) {
                    widest = std::max(widest, end - entries[order[first]].offset);
                    cuts.push_back(i + 1);
                    first = i + 1;
                }
            }
            // A chunk starts on a page (bulk_read then reads it with O_DIRECT).
            io::byte_buffer chunk(widest + kPage);
            double read_ms = 0, copy_ms = 0;
            for (size_t chunk_index = 0; chunk_index + 1 < cuts.size() && !error; ++chunk_index) {
                const uint64_t begin = entries[order[cuts[chunk_index]]].offset / kPage * kPage,
                               end = entries[order[cuts[chunk_index + 1] - 1]].offset +
                                     bytes[order[cuts[chunk_index + 1] - 1]];
                auto t0 = std::chrono::steady_clock::now();
                io::bulk_read(path_, begin, chunk.data(), end - begin, team);
                auto t1 = std::chrono::steady_clock::now();
                const size_t first = cuts[chunk_index];
                team.for_each(
                    cuts[chunk_index + 1] - first,
                    [&](size_t j, size_t) {
                        const uint32_t leaf = order[first + j];
                        check(leaf, chunk.data() + (entries[leaf].offset - begin));
                    },
                    64);
                auto t2 = std::chrono::steady_clock::now();
                read_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                copy_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
            }
            io::note_load_step("ivf.read", read_ms, header.bytes - header.data_begin);
            io::note_load_step("ivf.expand", copy_ms);
            if (error)
                std::rethrow_exception(error);
        } else
            throw std::invalid_argument("unknown persisted IVF backend");
        active = true;
    }
};
persisted_ivf::persisted_ivf(const std::string& path,
                             const ivf_source& index,
                             ivf_backend mode,
                             const exec::team& team,
                             bool direct,
                             bool defer,
                             const uint64_t* expected_identity)
    : state_(std::make_unique<impl>(path, index, mode, team, direct, defer, expected_identity)) {}

uint64_t ivf_fingerprint(const ivf_source& source, const exec::team& team) {
    return fingerprint(source, team);
}

void persisted_ivf::load_payload(const exec::team& team) {
    state_->activate(team);
}

persisted_ivf::~persisted_ivf() = default;

bool persisted_ivf::has_partition_reader() const {
    return state_->active && state_->backend == ivf_backend::kPartition;
}

int persisted_ivf::partition_fd() const {
    if (!has_partition_reader())
        throw std::logic_error("IVF partition reader unavailable");
    return state_->extent.view().first_fd();
}

const io::striped_file& persisted_ivf::partition_file() const {
    if (!has_partition_reader())
        throw std::logic_error("IVF partition reader unavailable");
    return state_->extent.view();
}

persisted_ivf::read_extent persisted_ivf::leaf_extent(size_t leaf, size_t align) const {
    const auto& state = *state_;
    const auto& entry = state.entries.at(leaf);
    const auto bytes = state.bytes.at(leaf);
    if (!align || align > kPage || (align & (align - 1)) || align < 512)
        throw std::invalid_argument("IVF extent alignment must be a power of two in 512..4096");
    const auto start = entry.offset / align * align;
    if (!bytes)
        return {start, 0, 0};
    return {start,
            size_t((entry.offset + bytes + align - 1) / align * align - start),
            size_t(entry.offset - start)};
}

void persisted_ivf::read_partition_extent(uint64_t offset,
                                          size_t bytes,
                                          unsigned char* data,
                                          size_t capacity) const {
    const auto& state = *state_;
    if (!has_partition_reader())
        throw std::logic_error("IVF partition reader unavailable");
    if (offset % kPage || bytes % kPage || capacity < bytes ||
        (bytes && (!data || reinterpret_cast<uintptr_t>(data) % kPage)))
        throw std::invalid_argument("IVF extent buffer size/alignment");
    if (bytes)
        io::pread_striped(state.extent.view(), data, bytes, offset);
}

ivf_leaf_view persisted_ivf::partition_view(size_t leaf,
                                            uint64_t offset,
                                            const unsigned char* data,
                                            size_t bytes) const {
    const auto& state = *state_;
    const auto& entry = state.entries.at(leaf);
    const auto payload = state.bytes.at(leaf);
    if (payload && (!data || entry.offset < offset || entry.offset - offset > bytes ||
                    payload > bytes - (entry.offset - offset)))
        throw std::invalid_argument("IVF payload outside shared extent");
    ivf_leaf_view view{payload ? data + (entry.offset - offset) : nullptr,
                       size_t(entry.tokens),
                       (size_t(entry.tokens) + 31) / 32 * 32,
                       size_t(state.header.padded_dim / 8)};
    if (crc(view.codes(), payload) != entry.crc)
        throw std::runtime_error("IVF partition checksum mismatch");
    if (payload)
        validate_view(view, state.header.num_docs);
    return view;
}

ivf_leaf_view persisted_ivf::read_partition(size_t leaf,
                                            unsigned char* data,
                                            size_t capacity) const {
    const auto extent = leaf_extent(leaf);
    read_partition_extent(extent.offset, extent.bytes, data, capacity);
    return partition_view(leaf, extent.offset, data, extent.bytes);
}

bool persisted_ivf::has_resident_view() const {
    return state_->active && state_->backend == ivf_backend::kResident;
}

ivf_leaf_view persisted_ivf::resident_view(size_t leaf) const {
    const auto& state = *state_;
    if (!has_resident_view())
        throw std::logic_error("resident IVF view unavailable");
    const auto& entry = state.entries.at(leaf);
    return {entry.tokens ? state.resident.data() + state.mem.at(leaf) : nullptr,
            size_t(entry.tokens),
            (size_t(entry.tokens) + 31) / 32 * 32,
            size_t(state.header.padded_dim / 8)};
}

void persisted_ivf::read_leaf(size_t leaf, ivf_leaf_buffer& buffer) const {
    auto& state = *state_;
    if (!state.active)
        throw std::logic_error("IVF payload not activated");
    const auto& entry = state.entries.at(leaf);
    buffer.tokens = entry.tokens;
    buffer.padded_tokens = (entry.tokens + 31) / 32 * 32;
    buffer.code_stride = state.header.padded_dim / 8;
    const size_t bytes = payload_size(entry.tokens, buffer.code_stride);
    buffer.bytes.resize(bytes);
    if (!bytes)
        return;
    if (state.backend == ivf_backend::kPartition)
        throw std::logic_error("partition backend requires owned extent handle");
    // Checked when it was loaded.
    std::memcpy(buffer.bytes.data(), state.resident.data() + state.mem.at(leaf), bytes);
}

ivf_file_info persisted_ivf::info() const {
    const auto& header = state_->header;
    return {header.num_leaves,
            header.num_tokens,
            header.bytes - header.data_begin,
            header.bytes,
            header.identity};
}

size_t persisted_ivf::resident_payload_bytes() const {
    return state_->resident.size();
}

size_t persisted_ivf::leaf_tokens(size_t leaf) const {
    return state_->entries.at(leaf).tokens;
}

}  // namespace mars::storage
