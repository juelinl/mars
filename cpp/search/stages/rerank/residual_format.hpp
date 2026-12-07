#pragma once
// The residual tier's file format, shared by the reader (residual_store.cpp: open, validate,
// read) and the writers (residual_format.cpp: grouped images, high and low planes).
// Internal to search/stages/rerank.
#include <fcntl.h>
#include <unistd.h>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "core/quantization.hpp"
#include "search/one_bit_index.hpp"
#include "storage/block_hash.hpp"

namespace mars::search::residual_format {
using Clock = std::chrono::steady_clock;

// Milliseconds from a to b.
inline double ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
}

// Every version starts with an 8-byte magic and a file_header at byte 8; all fields are native
// little-endian uint64. A document's records are its tokens' codes (padded * bits / 8 bytes each),
// then its tokens' float scales.
// - v2: a page_header at byte 96, one doc_location per document at byte 128, then 4 KiB pages in
//   layout 3 ("grouped"), whole documents placed so that each touches the fewest pages its size
//   allows.
// - v3 "codes": v2 with codes only, no scales. It holds a low plane, whose scales are the
//   high plane's / 16 (residual_plane_records); it is read only to rebuild 8-bit records.
// Format v1 ("tight", offsets and records back to back) and the v2 layouts 1 ("aligned") and 2
// ("tails") were removed in 2026-11; no bundle uses them, and the reader refuses them.
// The magics' CHR2 prefix marks identities hashed with block_hash.
constexpr uint64_t kMissing = UINT64_MAX;
constexpr char kPagedMagic[8] = {'C', 'H', 'R', '2', 'R', '4', '0', '2'};
constexpr char kCodesMagic[8] = {'C', 'H', 'R', '2', 'R', '4', '0', '3'};
constexpr uint64_t kPageBytes = 4096;

// The file's shape and identity: format version, sign bits per dimension (`resident`, 1),
// residual bits per dimension (4 or 8), tokens, dimension, padded dimension, documents, converted
// documents, and the hashes of the index's one-bit codes, document mapping and rotation.
struct file_header {
    uint64_t version = 1, resident = 1, residual = 4, num_tokens = 0, dim = 0, padded_dim = 0,
             num_docs = 0, converted = 0, signs = 0, mapping = 0, rotation = 0;
};

static_assert(sizeof(file_header) == 11 * 8);

// The layout (always 3), the page size, the end of the body region (the file size; the removed
// layout 2 put tail pages after it) and the file size.
struct page_header {
    uint64_t layout = 0, page_size = kPageBytes, body_end = 0, file_end = 0;
};

// A document's byte offsets: its body (the whole document; `missing` for an empty one) and its
// tail, always `missing` (the removed layout 2 split documents into a body and a tail).
struct doc_location {
    uint64_t body = kMissing, tail = kMissing;
};

static_assert(sizeof(page_header) == 32 && sizeof(doc_location) == 16);

// A file descriptor opened on construction (throws on failure) and closed on destruction.
struct posix_file {
    int fd;

    explicit posix_file(const std::string& p, int flags = O_RDONLY)
        : fd(open(p.c_str(), flags, 0644)) {
        if (fd < 0)
            throw std::system_error(errno, std::generic_category(), p);
    }

    ~posix_file() { close(fd); }
};

// pread / pwrite of the whole range, retrying on EINTR; throws on an error or a short file.
inline void read_at(int fd, void* data, size_t bytes, uint64_t offset) {
    auto* p = static_cast<char*>(data);
    while (bytes) {
        auto n = pread(fd, p, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("disk residual read failed/truncated");
        p += n;
        bytes -= n;
        offset += n;
    }
}

inline void write_at(int fd, const void* data, size_t bytes, uint64_t offset) {
    auto* p = static_cast<const char*>(data);
    while (bytes) {
        auto n = pwrite(fd, p, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("disk residual write failed");
        p += n;
        bytes -= n;
        offset += n;
    }
}

inline uint64_t hash_bytes(const void* ptr, size_t n, const exec::team& team) {
    return block_hash(ptr, n, team);
}

// n rounded up to whole pages.
inline uint64_t align_page(uint64_t n) {
    return (n + kPageBytes - 1) / kPageBytes * kPageBytes;
}

// The index's sizes and the hashes of its document mapping and rotation; the sign hash is left 0.
// Cheap, and needs no document codes.
file_header shape_identity(const tier_source& source, const exec::team& team);
// shape_identity plus the hash of every one-bit code (reads all codes, so it is slow).
file_header identity(const tier_source& source, const exec::team& team);
// One token's record from its rotated row x (dim floats) and its sign bits (`resident`):
// dim * bits / 8 code bytes, then the float scale. 4-bit codes use the rerank kernels' nibble
// layout (ip16_fxu4); 8-bit codes take one byte per dimension. Throws if x's signs differ from
// `resident`.
void encode_record(const float* x,
                   size_t dim,
                   const uint8_t* resident,
                   uint8_t* out,
                   size_t bits,
                   scale_search search = scale_search::kSorted);

// Where plan_pages puts the documents: the page header and each document's location.
struct page_plan {
    page_header pages;
    std::vector<doc_location> locations;
};

// Places documents of doc_bytes[d] bytes in the grouped layout. With `order`, the documents go
// back to back in that order instead (see the definition).
page_plan plan_pages(const std::vector<uint64_t>& doc_bytes,
                     const std::vector<uint32_t>* order = nullptr);
}  // namespace mars::search::residual_format
