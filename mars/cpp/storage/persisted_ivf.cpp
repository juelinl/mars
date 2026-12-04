// The persisted IVF (storage/persisted_ivf.hpp): file formats v3 to v5, building, relayout,
// and the resident and partition backends.
#include "storage/persisted_ivf.hpp"
#include <fcntl.h>
#include <immintrin.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <system_error>
#include "core/block_hash.hpp"
#include "io/bulk_read.hpp"
#include "io/load_steps.hpp"
#include "io/striped_file.hpp"

namespace mars::storage {
namespace {
constexpr uint64_t page = 4096;
// Every supported version (3 to 5) shares this magic; its identity is the block_hash
// fingerprint (fingerprint below). Files of other versions are refused.
constexpr char magic[8] = {'C', 'H', 'I', 'V', 'F', '0', '0', '3'};

// The v3 and v4 header, 96 bytes. The bucket table follows it, then the payloads from data_begin
// (page aligned) to `bytes`, the file's length.
struct file_header {
    char magic_bytes[8]{};
    uint64_t version = 3, n = 0, d = 0, padded = 0, docs = 0, clusters = 0, identity = 0;
    uint64_t data_begin = 0, bytes = 0, table_crc = 0, header_crc = 0;
};

// One cluster in the bucket table: payload offset in the file, token count, payload CRC.
struct bucket_entry {
    uint64_t offset = 0, tokens = 0, crc = 0;
};

static_assert(sizeof(file_header) == 96 && sizeof(bucket_entry) == 24);

// File v5: the v3 fields, then the payload format (factor_format; IDs 0 int32 or 1 delta-coded;
// placement 0 packed or 1 page-aligned, informational only) and required_features (bits a reader
// must know: 1 delta IDs, 2 fp16 factors, 4 no factors), then the header checksum. Table entries
// as in v4 (tokens | payload bytes << 32).
struct file_header_v5 {
    char magic_bytes[8]{};
    uint64_t version = 5, n = 0, d = 0, padded = 0, docs = 0, clusters = 0, identity = 0;
    uint64_t data_begin = 0, bytes = 0, table_crc = 0;
    uint64_t factors = 0, ids = 0, placement = 0, required_features = 0;
    uint64_t header_crc = 0;
};

static_assert(sizeof(file_header_v5) == 128 &&
              offsetof(file_header_v5, table_crc) == offsetof(file_header, table_crc));
constexpr uint64_t feature_delta_ids = 1, feature_fp16_factors = 2, feature_no_factors = 4,
                   known_features = feature_delta_ids | feature_fp16_factors | feature_no_factors;

uint64_t aligned(uint64_t n) {
    if (n > uint64_t(std::numeric_limits<int64_t>::max()) - page)
        throw std::overflow_error("IVF offset overflow");
    return (n + page - 1) / page * page;
}

// 4 KiB pages a payload of `bytes` at `offset` touches.
uint64_t pages_touched(uint64_t offset, uint64_t bytes) {
    return (offset % page + bytes + page - 1) / page;
}

// CRC-32C with the SSE4.2 crc32 instruction (8 bytes per step, then the tail bytes), from 0 and
// not inverted.
uint64_t crc(const void* data, size_t bytes) {
    auto p = static_cast<const uint8_t*>(data);
    uint64_t value = 0;
    while (bytes >= 8) {
        uint64_t word;
        std::memcpy(&word, p, 8);
        value = _mm_crc32_u64(value, word);
        p += 8;
        bytes -= 8;
    }
    while (bytes--) {
        value = _mm_crc32_u8(uint32_t(value), *p++);
    }
    return value;
}

// File v4 (delta-coded document IDs, decode_delta_ids): a table entry's tokens field holds the
// token count in its low 32 bits and the cluster's payload bytes in its high 32 bits.
constexpr uint64_t delta_version = 4, format_version = 5;

// A file's payload format, from its header (v3: fp32 factors and int32 IDs; v4: fp32 factors and
// delta-coded IDs; v5: as the header names them).
struct layout {
    uint64_t version = 3;
    factor_format factors = factor_format::fp32;
    bool delta = false, aligned = false;

    size_t header_bytes() const {
        return version == format_version ? sizeof(file_header_v5) : sizeof(file_header);
    }

    bool sized_table() const {
        return version >= delta_version;
    }  // table entries carry the payload bytes

    // Codes and factors of a cluster (IDs follow).
    uint64_t fixed_bytes(uint64_t tokens, uint64_t stride) const {
        return (tokens + 31) / 32 * 32 * (stride + factor_bytes(factors));
    }
};

// Parses the header at the start of `raw` (at least 128 bytes) into `h` (the fields v3 to v5
// share) and returns its layout. Throws unless it is a valid v3, v4 or v5 header.
layout parse_header(const uint8_t* raw, file_header& h) {
    std::memcpy(&h, raw, sizeof(h));
    layout lay;
    if (std::memcmp(h.magic_bytes, magic, 8))
        throw std::runtime_error("invalid persisted IVF header");
    lay.version = h.version;
    if (h.version == 3 || h.version == delta_version) {
        if (h.header_crc != crc(&h, offsetof(file_header, header_crc)))
            throw std::runtime_error("invalid persisted IVF header");
        lay.delta = h.version == delta_version;
        return lay;
    }
    if (h.version != format_version)
        throw std::runtime_error("unsupported persisted IVF version");
    file_header_v5 v;
    std::memcpy(&v, raw, sizeof(v));
    if (v.header_crc != crc(&v, offsetof(file_header_v5, header_crc)))
        throw std::runtime_error("invalid persisted IVF header");
    if (v.required_features & ~known_features)
        throw std::runtime_error(
            "persisted IVF needs features this reader lacks (rebuild or update)");
    if (v.factors > 2 || v.ids > 1 || v.placement > 1)
        throw std::runtime_error("invalid persisted IVF format");
    lay.factors = factor_format(v.factors);
    lay.delta = v.ids == 1;
    lay.aligned = v.placement == 1;
    const uint64_t expected = (lay.delta ? feature_delta_ids : 0) |
                              (lay.factors == factor_format::fp16 ? feature_fp16_factors : 0) |
                              (lay.factors == factor_format::none ? feature_no_factors : 0);
    if (v.required_features != expected)
        throw std::runtime_error("persisted IVF features do not match its format");
    return lay;
}

// The header bytes for `h` in `lay`'s version (checksums filled in).
std::vector<uint8_t> header_bytes(file_header h, const layout& lay) {
    std::vector<uint8_t> out(lay.header_bytes());
    std::memcpy(h.magic_bytes, magic, 8);
    h.version = lay.version;
    if (lay.version != format_version) {
        h.header_crc = crc(&h, offsetof(file_header, header_crc));
        std::memcpy(out.data(), &h, sizeof(h));
        return out;
    }
    file_header_v5 v;
    std::memcpy(&v, &h, offsetof(file_header, header_crc));
    v.factors = uint64_t(lay.factors);
    v.ids = lay.delta ? 1 : 0;
    v.placement = lay.aligned ? 1 : 0;
    v.required_features = (lay.delta ? feature_delta_ids : 0) |
                          (lay.factors == factor_format::fp16 ? feature_fp16_factors : 0) |
                          (lay.factors == factor_format::none ? feature_no_factors : 0);
    v.header_crc = crc(&v, offsetof(file_header_v5, header_crc));
    std::memcpy(out.data(), &v, sizeof(v));
    return out;
}

uint64_t round64(uint64_t n) {
    return (n + 63) / 64 * 64;
}

// Bits needed for v (0 for 0).
unsigned bit_width(uint32_t v) {
    return v ? 32 - unsigned(__builtin_clz(v)) : 0;
}

// The size of n sorted IDs delta-coded per 32-entry tile (decode_delta_ids describes the format).
uint64_t delta_ids_bytes(const doc_id_t* ids, size_t n) {
    uint64_t bytes = 0;
    for (size_t i = 0; i < n; i += 32) {
        const size_t m = std::min<size_t>(32, n - i);
        uint32_t widest = 0;
        for (size_t j = 1; j < m; ++j) {
            if (ids[i + j] < ids[i + j - 1])
                throw std::runtime_error("delta IDs need IDs sorted within a cluster");
            widest = std::max(widest, uint32_t(ids[i + j] - ids[i + j - 1]));
        }
        bytes += 5 + ((m - 1) * bit_width(widest) + 7) / 8;
    }
    return bytes;
}

// Writes the delta-coded tiles of n sorted IDs at `out` (delta_ids_bytes bytes).
void encode_delta_ids(const doc_id_t* ids, size_t n, uint8_t* out) {
    for (size_t i = 0; i < n; i += 32) {
        const size_t m = std::min<size_t>(32, n - i);
        uint32_t widest = 0;
        for (size_t j = 1; j < m; ++j)
            widest = std::max(widest, uint32_t(ids[i + j] - ids[i + j - 1]));
        const unsigned w = bit_width(widest);
        std::memcpy(out, &ids[i], 4);
        out[4] = uint8_t(w);
        out += 5;
        uint64_t acc = 0;
        unsigned have = 0;
        for (size_t j = 1; j < m; ++j) {
            acc |= uint64_t(uint32_t(ids[i + j] - ids[i + j - 1])) << have;
            for (have += w; have >= 8; have -= 8) {
                *out++ = uint8_t(acc);
                acc >>= 8;
            }
        }
        if (have)
            *out++ = uint8_t(acc);
    }
}

// The payload bytes of a v3 cluster (and of every cluster expanded resident) from its token
// count: padded tokens x (code stride + 4 factor bytes + 4 ID bytes).
uint64_t payload_size(uint64_t n, uint64_t stride) {
    if (n > uint64_t(std::numeric_limits<int>::max()) || stride > 128)
        throw std::runtime_error("IVF cluster size/dimension out of range");
    return ((n + 31) / 32) * 32 * (stride + 8);
}

// The IVF's identity: the source's arrays and its rotation (the image of each basis vector),
// hashed. Throws unless the source is complete and consistent.
uint64_t fingerprint(const ivf_source& s) {
    if (!s.has_ivf || !s.rotate || !s.n || !s.d || s.d > s.padded_dim || s.padded_dim % 64 ||
        s.padded_dim > 1024 || s.one_bit_code_size != s.n * (s.padded_dim / 8) ||
        s.one_bit_factor_size != s.n || s.doc_ids_size != s.n ||
        s.doc_ptrs_size != s.num_docs + 1 || s.doc_ptrs[0] != 0 ||
        size_t(s.doc_ptrs[s.doc_ptrs_size - 1]) != s.n || s.inv_list_size != s.n ||
        s.cluster_pos_size != s.n_clusters + 1 || s.cluster_pos[0] != 0 ||
        s.cluster_pos[s.cluster_pos_size - 1] != s.n)
        throw std::invalid_argument(
            "IVF identity requires original codes, scales and complete mappings");
    // Each array's block_hash, chained.
    uint64_t h = 14695981039346656037ULL;
    auto append = [&](const void* data, size_t bytes) {
        const uint64_t part = block_hash(data, bytes);
        h = fnv1a(&part, sizeof(part), h);
    };
    append(s.one_bit_code, s.one_bit_code_size);
    append(s.one_bit_factor, s.one_bit_factor_size * 4);
    append(s.doc_ptrs, s.doc_ptrs_size * sizeof(doc_offset_t));
    append(s.doc_ids, s.doc_ids_size * sizeof(doc_id_t));
    append(s.inv_list, s.inv_list_size * sizeof(token_id_t));
    append(s.cluster_pos, s.cluster_pos_size * sizeof(size_t));
    std::vector<float> basis(s.d), rotated(s.padded_dim);
    for (size_t i = 0; i < s.d; ++i) {
        basis[i] = 1;
        s.rotate(basis.data(), rotated.data());
        basis[i] = 0;
        append(rotated.data(), rotated.size() * 4);
    }
    return h;
}

void read_at(int fd, void* ptr, size_t bytes, uint64_t offset) {
    auto p = static_cast<char*>(ptr);
    while (bytes) {
        auto n = pread(fd, p, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0)
            throw std::system_error(errno, std::generic_category(), "IVF read");
        if (n == 0)
            throw std::runtime_error("truncated IVF file");
        p += n;
        bytes -= n;
        offset += n;
    }
}

void write_at(int fd, const void* ptr, size_t bytes, uint64_t offset) {
    auto p = static_cast<const char*>(ptr);
    while (bytes) {
        auto n = pwrite(fd, p, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("IVF write failed");
        p += n;
        bytes -= n;
        offset += n;
    }
}

// Checks a stored view (any factor format; IDs only when stored as int32): finite factors, IDs
// in range and sorted.
void validate_view(const ivf_cluster_view& v, size_t docs) {
    if (const float* f = v.factors()) {
        for (size_t i = 0; i < v.tokens; ++i)
            if (!std::isfinite(f[i]))
                throw std::runtime_error("invalid IVF scales");
    } else if (const uint16_t* half = v.half_factors()) {
        for (size_t i = 0; i < v.tokens; ++i)
            if ((half[i] & 0x7c00) == 0x7c00)
                throw std::runtime_error("invalid IVF scales");
    }
    if (const doc_id_t* ids = v.doc_ids())
        for (size_t i = 0; i < v.tokens; ++i)
            if (ids[i] < 0 || size_t(ids[i]) >= docs || (i && ids[i] < ids[i - 1]))
                throw std::runtime_error("invalid IVF document IDs/scales");
}

// Checks a v3-layout buffer or view: IDs in range and sorted, finite factors.
template <class Buffer>
void validate_buffer(const Buffer& b, size_t docs) {
    const auto ids = b.doc_ids();
    const auto factors = b.factors();
    for (size_t i = 0; i < b.tokens; ++i) {
        if (ids[i] < 0 || size_t(ids[i]) >= docs || (i && ids[i] < ids[i - 1]) ||
            !std::isfinite(factors[i]))
            throw std::runtime_error("invalid IVF document IDs/scales");
    }
}
}  // namespace

const char* factor_format_name(factor_format f) {
    return f == factor_format::fp32 ? "fp32" : f == factor_format::fp16 ? "fp16" : "none";
}

factor_format parse_factor_format(const std::string& name) {
    if (name == "fp32")
        return factor_format::fp32;
    if (name == "fp16")
        return factor_format::fp16;
    if (name == "none")
        return factor_format::none;
    throw std::invalid_argument("factor format must be fp32, fp16 or none: " + name);
}

void expand_factors(ivf_cluster_view& v, std::vector<float>& scratch, std::vector<float>& ones) {
    if (v.separate_factors || !v.data || v.factors_stored == factor_format::fp32)
        return;
    if (v.factors_stored == factor_format::fp16) {
        const uint16_t* half = v.half_factors();
        scratch.resize(v.padded_tokens);
        size_t i = 0;
        for (; i + 16 <= v.padded_tokens;
             i += 16)  // vcvtph2ps: 16 halves to 16 floats, then the tail one at a time
            _mm512_storeu_ps(
                scratch.data() + i,
                _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(half + i))));
        for (; i < v.padded_tokens; ++i)
            scratch[i] = _cvtsh_ss(half[i]);
        v.separate_factors = scratch.data();
    } else {
        if (ones.size() < v.padded_tokens)
            ones.assign(v.padded_tokens, 1.0f);
        v.separate_factors = ones.data();
    }
}

void decode_delta_ids(const ivf_cluster_view& v, std::vector<doc_id_t>& out) {
    out.assign(v.padded_tokens, -1);
    const uint8_t* p = v.delta_ids;
    const uint8_t* const end = p + v.delta_bytes;
    for (size_t i = 0; i < v.tokens; i += 32) {
        const size_t m = std::min<size_t>(32, v.tokens - i);
        if (!p || end - p < 5)
            throw std::runtime_error("delta IDs truncated");
        int32_t base;
        std::memcpy(&base, p, 4);
        const unsigned w = p[4];
        p += 5;
        const size_t bytes = ((m - 1) * w + 7) / 8;
        if (w > 32 || size_t(end - p) < bytes)
            throw std::runtime_error("malformed delta IDs");
        const uint64_t mask = (uint64_t(1) << w) - 1;
        int64_t id = base;
        out[i] = base;
        uint64_t acc = 0;
        unsigned have = 0;
        const uint8_t* q = p;
        for (size_t j = 1; j < m; ++j) {
            while (have < w) {
                acc |= uint64_t(*q++) << have;
                have += 8;
            }
            id += int64_t(acc & mask);
            acc >>= w;
            have -= w;
            if (id > std::numeric_limits<int>::max())
                throw std::runtime_error("delta ID overflow");
            out[i + j] = int(id);
        }
        p += bytes;
    }
}

uint64_t build_persisted_ivf(const std::string& path,
                             const ivf_source& index,
                             const std::function<void(size_t, ivf_cluster_buffer&)>& produce,
                             bool parallel_produce) {
    file_header h;
    std::memcpy(h.magic_bytes, magic, 8);
    h.n = index.n;
    h.d = index.d;
    h.padded = index.padded_dim;
    h.docs = index.num_docs;
    h.clusters = index.n_clusters;
    h.identity = fingerprint(index);
    if (h.clusters >
        (uint64_t(std::numeric_limits<int64_t>::max()) - sizeof(h)) / sizeof(bucket_entry))
        throw std::overflow_error("IVF metadata overflow");
    std::vector<bucket_entry> entries(h.clusters);
    h.data_begin = aligned(sizeof(h) + entries.size() * sizeof(bucket_entry));
    uint64_t next = h.data_begin;
    for (size_t c = 0; c < entries.size(); ++c) {
        auto begin = index.cluster_pos[c], end = index.cluster_pos[c + 1];
        if (end < begin)
            throw std::runtime_error("IVF offsets decrease");
        entries[c] = {next, end - begin, 0};
        next += payload_size(end - begin, h.padded / 8);
        aligned(next);
    }
    h.bytes = aligned(next);
    int fd = open(path.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0)
        throw std::system_error(errno, std::generic_category(), path);
    try {
        if (ftruncate(fd, h.bytes))
            throw std::system_error(errno, std::generic_category(), "IVF resize");
        // Clusters are produced, validated and checksummed in batches (in parallel when the
        // producer allows it), then written in order.
        const size_t batch = parallel_produce ? 8192 : 1;
        std::vector<ivf_cluster_buffer> buffers(std::min(batch, entries.size()));
        // A bounded staging buffer turns many short clusters into fewer, larger writes.
        constexpr size_t chunk = 4 * 1024 * 1024;
        std::vector<uint8_t> staging;
        staging.reserve(chunk);
        uint64_t write_pos = h.data_begin;
        for (size_t first = 0; first < entries.size(); first += batch) {
            const size_t last = std::min(entries.size(), first + batch);
            std::exception_ptr failure;
            std::mutex failure_mutex;
#pragma omp parallel for schedule(dynamic, 64) if (parallel_produce)
            for (size_t c = first; c < last; ++c) {
                try {
                    auto& buffer = buffers[c - first];
                    produce(c, buffer);
                    const auto bytes = payload_size(entries[c].tokens, h.padded / 8);
                    if (buffer.tokens != entries[c].tokens ||
                        buffer.padded_tokens != (buffer.tokens + 31) / 32 * 32 ||
                        buffer.code_stride != h.padded / 8 || buffer.bytes.size() != bytes)
                        throw std::runtime_error("IVF producer layout mismatch");
                    validate_buffer(buffer, h.docs);
                    entries[c].crc = crc(buffer.bytes.data(), buffer.bytes.size());
                } catch (...) {
                    std::lock_guard<std::mutex> lock(failure_mutex);
                    if (!failure)
                        failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
            for (size_t c = first; c < last; ++c) {
                const auto& buffer = buffers[c - first];
                const auto bytes = buffer.bytes.size();
                if (staging.size() + bytes > chunk && !staging.empty()) {
                    write_at(fd, staging.data(), staging.size(), write_pos);
                    write_pos += staging.size();
                    staging.clear();
                }
                if (bytes > chunk) {
                    write_at(fd, buffer.bytes.data(), bytes, write_pos);
                    write_pos += bytes;
                } else
                    staging.insert(staging.end(), buffer.bytes.begin(), buffer.bytes.end());
            }
        }
        if (!staging.empty())
            write_at(fd, staging.data(), staging.size(), write_pos);
        h.table_crc = crc(entries.data(), entries.size() * sizeof(bucket_entry));
        h.header_crc = crc(&h, offsetof(file_header, header_crc));
        write_at(fd, entries.data(), entries.size() * sizeof(bucket_entry), sizeof(h));
        // The header is written last, after the payload is synced: an incomplete file has a zero
        // header and is refused when opened.
        if (fsync(fd))
            throw std::system_error(errno, std::generic_category(), "IVF payload fsync");
        write_at(fd, &h, sizeof(h), 0);
        if (fsync(fd))
            throw std::system_error(errno, std::generic_category(), "IVF header fsync");
        close(fd);
    } catch (...) {
        close(fd);
        unlink(path.c_str());
        throw;
    }
    return h.identity;
}

uint64_t ivf_payload_bytes(uint64_t tokens, uint64_t stride) {
    return payload_size(tokens, stride);
}

void validate_ivf_cluster(const ivf_cluster_buffer& buffer,
                          uint64_t tokens,
                          uint64_t stride,
                          uint64_t docs) {
    if (buffer.tokens != tokens || buffer.padded_tokens != (buffer.tokens + 31) / 32 * 32 ||
        buffer.code_stride != stride || buffer.bytes.size() != payload_size(tokens, stride))
        throw std::runtime_error("IVF producer layout mismatch");
    validate_buffer(buffer, docs);
}

io::byte_buffer relayout_persisted_ivf_image(const ivf_relayout_source& src,
                                             const std::vector<uint32_t>& order,
                                             bool page_aligned,
                                             bool delta_ids,
                                             factor_format factors) {
    const uint64_t clusters = src.clusters;
    if (src.tokens.size() != clusters || src.payload_bytes.size() != clusters || !src.payload)
        throw std::invalid_argument("IVF relayout source incomplete");
    if (order.size() != clusters)
        throw std::invalid_argument("IVF order must list every cluster");
    std::vector<bool> seen(clusters, false);
    for (uint32_t c : order) {
        if (c >= clusters || seen[c])
            throw std::invalid_argument("IVF order is not a permutation");
        seen[c] = true;
    }
    layout from;
    from.factors = src.factors;
    from.delta = src.delta;
    if (factors != from.factors && from.factors != factor_format::fp32)
        throw std::invalid_argument(std::string("IVF factors stored as ") +
                                    factor_format_name(from.factors) + " cannot be rewritten as " +
                                    factor_format_name(factors));
    // The output: v5 when its factors are not fp32, else v4 with delta-coded IDs, else v3. A
    // delta-coded source stays delta-coded.
    layout to;
    to.factors = factors;
    to.delta = delta_ids || from.delta;
    to.aligned = page_aligned;
    to.version = factors != factor_format::fp32 ? format_version : to.delta ? delta_version : 3;
    const uint64_t stride = src.padded / 8;
    const auto& tokens = src.tokens;
    const auto& in_bytes = src.payload_bytes;
    // Each cluster's output size.
    std::vector<uint64_t> out_bytes(clusters, 0);
    std::exception_ptr error;
#pragma omp parallel
    {
        ivf_cluster_buffer scratch;
#pragma omp for schedule(dynamic, 1024)
        for (size_t c = 0; c < clusters; ++c) {
            if (!tokens[c])
                continue;
            try {
                const uint64_t padded = (tokens[c] + 31) / 32 * 32,
                               in_fixed = from.fixed_bytes(tokens[c], stride);
                uint64_t ids;
                if (!to.delta)
                    ids = padded * sizeof(int);
                else if (from.delta)
                    ids =
                        in_bytes[c] - in_fixed;  // copied as is (its padding to 64 bytes included)
                else
                    ids = delta_ids_bytes(
                        reinterpret_cast<const doc_id_t*>(src.payload(c, scratch) + in_fixed),
                        tokens[c]);
                const uint64_t bytes = to.fixed_bytes(tokens[c], stride) + ids;
                out_bytes[c] = to.sized_table() ? round64(bytes) : bytes;
            } catch (...) {
#pragma omp critical
                if (!error)
                    error = std::current_exception();
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    std::vector<bucket_entry> moved(clusters);
    // The new offsets first (page-aligned placement pads, so the data region may grow).
    file_header out_h;
    out_h.n = src.n;
    out_h.d = src.d;
    out_h.padded = src.padded;
    out_h.docs = src.docs;
    out_h.clusters = clusters;
    out_h.identity = src.identity;
    out_h.data_begin = aligned(to.header_bytes() + clusters * sizeof(bucket_entry));
    uint64_t next = out_h.data_begin;
    for (uint32_t c : order) {
        const uint64_t size = out_bytes[c];
        if (page_aligned && size && next % page &&
            pages_touched(next, size) > (size + page - 1) / page)
            next = aligned(next);
        moved[c].offset = next;
        if (to.sized_table()) {
            if (tokens[c] > 0xffffffff || size > 0xffffffff)
                throw std::runtime_error("IVF cluster too large for v4");
            moved[c].tokens = tokens[c] | size << 32;
        } else {
            moved[c].tokens = tokens[c];
        }
        next += size;
    }
    out_h.bytes = aligned(next);
    io::byte_buffer image(out_h.bytes);
    uint8_t* out = image.data();
    const size_t pages = out_h.bytes / page;
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < pages; ++p)
        std::memset(out + p * page, 0, page);
#pragma omp parallel
    {
        ivf_cluster_buffer scratch;
#pragma omp for schedule(dynamic, 1024)
        for (size_t c = 0; c < clusters; ++c) {
            if (!out_bytes[c]) {
                moved[c].crc = 0;
                continue;
            }
            try {
                const uint64_t n = tokens[c], padded = (n + 31) / 32 * 32, codes = padded * stride;
                const uint8_t* source = src.payload(c, scratch);
                uint8_t* dst = out + moved[c].offset;
                std::memcpy(dst, source, codes);
                // Factors: copied, rounded to fp16 (nearest), or dropped.
                if (to.factors == from.factors) {
                    std::memcpy(dst + codes, source + codes, padded * factor_bytes(to.factors));
                } else if (to.factors == factor_format::fp16) {
                    const float* f = reinterpret_cast<const float*>(source + codes);
                    auto* half = reinterpret_cast<uint16_t*>(dst + codes);
                    for (size_t i = 0; i < padded; ++i)
                        half[i] = _cvtss_sh(f[i], _MM_FROUND_TO_NEAREST_INT);
                }
                const uint64_t in_fixed = from.fixed_bytes(n, stride),
                               out_fixed = to.fixed_bytes(n, stride);
                if (to.delta == from.delta)
                    std::memcpy(dst + out_fixed,
                                source + in_fixed,
                                from.delta ? in_bytes[c] - in_fixed : padded * sizeof(int));
                else  // int32 source, delta output
                    encode_delta_ids(
                        reinterpret_cast<const doc_id_t*>(source + in_fixed), n, dst + out_fixed);
                moved[c].crc = crc(dst, out_bytes[c]);
            } catch (...) {
#pragma omp critical
                if (!error)
                    error = std::current_exception();
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    out_h.table_crc = crc(moved.data(), moved.size() * sizeof(bucket_entry));
    const auto head = header_bytes(out_h, to);
    std::memcpy(out, head.data(), head.size());
    std::memcpy(out + head.size(), moved.data(), moved.size() * sizeof(bucket_entry));
    return image;
}

void relayout_persisted_ivf(const std::string& source,
                            const std::string& output,
                            const std::vector<uint32_t>& order,
                            bool page_aligned,
                            bool delta_ids,
                            factor_format factors) {
    int in = open(source.c_str(), O_RDONLY | O_CLOEXEC);
    if (in < 0)
        throw std::system_error(errno, std::generic_category(), source);
    file_header h;
    layout from;
    std::vector<bucket_entry> entries;
    std::vector<uint8_t> data;
    try {
        std::array<uint8_t, sizeof(file_header_v5)> raw{};
        read_at(in, raw.data(), raw.size(), 0);
        from = parse_header(raw.data(), h);
        entries.resize(h.clusters);
        read_at(in, entries.data(), entries.size() * sizeof(bucket_entry), from.header_bytes());
        if (h.table_crc != crc(entries.data(), entries.size() * sizeof(bucket_entry)))
            throw std::runtime_error("IVF metadata checksum");
        data.resize(h.bytes - h.data_begin);
        read_at(in, data.data(), data.size(), h.data_begin);
    } catch (...) {
        close(in);
        throw;
    }
    close(in);
    ivf_relayout_source src;
    src.n = h.n;
    src.d = h.d;
    src.padded = h.padded;
    src.docs = h.docs;
    src.clusters = h.clusters;
    src.identity = h.identity;
    src.factors = from.factors;
    src.delta = from.delta;
    src.tokens.resize(h.clusters);
    src.payload_bytes.resize(h.clusters);
    const uint64_t stride = h.padded / 8;
    for (size_t c = 0; c < h.clusters; ++c) {
        const auto& e = entries[c];
        src.tokens[c] = from.sized_table() ? e.tokens & 0xffffffff : e.tokens;
        src.payload_bytes[c] =
            from.sized_table() ? e.tokens >> 32 : payload_size(src.tokens[c], stride);
        if (e.offset < h.data_begin || e.offset + src.payload_bytes[c] > h.bytes)
            throw std::runtime_error("IVF cluster exceeds file");
    }
    src.payload = [&](size_t c, ivf_cluster_buffer&) {
        const uint8_t* p = data.data() + (entries[c].offset - h.data_begin);
        if (src.payload_bytes[c] && crc(p, src.payload_bytes[c]) != entries[c].crc)
            throw std::runtime_error("IVF cluster checksum");
        return p;
    };
    const auto image = relayout_persisted_ivf_image(src, order, page_aligned, delta_ids, factors);
    data = {};
    const size_t head =
        factors != factor_format::fp32 ? sizeof(file_header_v5) : sizeof(file_header);
    int fd = open(output.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0)
        throw std::system_error(errno, std::generic_category(), output);
    try {
        if (ftruncate(fd, off_t(image.size())))
            throw std::system_error(errno, std::generic_category(), "IVF resize");
        write_at(fd, image.data() + head, image.size() - head, head);
        if (fsync(fd))
            throw std::system_error(errno, std::generic_category(), "IVF payload fsync");
        write_at(fd, image.data(), head, 0);  // last: an incomplete file has a zero header
        if (fsync(fd))
            throw std::system_error(errno, std::generic_category(), "IVF header fsync");
        close(fd);
    } catch (...) {
        close(fd);
        unlink(output.c_str());
        throw;
    }
}

struct persisted_ivf::impl {
    inline static std::atomic<uint64_t> next_id{1};
    const uint64_t id = next_id.fetch_add(1);
    io::striped_handle meta,
        extent;  // buffered (metadata) and partition (O_DIRECT) reads: one file, or its stripes
    file_header h;
    layout lay;
    std::vector<bucket_entry>
        entries;  // `tokens` holds the token count only (the v4 payload size moves to `bytes`)
    // Per cluster: payload bytes in the file (v3: from its token count; v4, v5: from the table)
    // and, when resident, the offset of its expanded (v3-layout) payload in `resident`.
    std::vector<uint64_t> bytes, mem;
    ivf_backend backend;
    std::string path_;
    bool direct_, active = false;
    io::byte_buffer resident;

    impl(const std::string& path,
         const ivf_source& index,
         ivf_backend mode,
         bool direct,
         bool defer,
         const uint64_t* expected)
        : backend(mode), path_(path), direct_(direct) {
        meta = io::striped_handle(path, O_RDONLY);
        try {
            std::array<uint8_t, sizeof(file_header_v5)> raw{};
            io::pread_striped(meta.view(), raw.data(), raw.size(), 0);
            lay = parse_header(raw.data(), h);
            if (h.n != index.n || h.d != index.d || h.padded != index.padded_dim ||
                h.docs != index.num_docs || h.clusters != index.n_clusters ||
                h.identity != (expected ? *expected : fingerprint(index)))
                throw std::runtime_error("persisted IVF/index identity mismatch");
            if (h.bytes != meta.size() || h.bytes % page ||
                h.data_begin != aligned(lay.header_bytes() + h.clusters * sizeof(bucket_entry)) ||
                h.data_begin > h.bytes)
                throw std::runtime_error("invalid IVF file length/metadata");
            entries.resize(h.clusters);
            io::pread_striped(meta.view(),
                              entries.data(),
                              entries.size() * sizeof(bucket_entry),
                              lay.header_bytes());
            if (h.table_crc != crc(entries.data(), entries.size() * sizeof(bucket_entry)))
                throw std::runtime_error("IVF metadata checksum");
            const uint64_t stride = h.padded / 8;
            bytes.resize(entries.size());
            for (size_t c = 0; c < entries.size(); ++c) {
                auto& e = entries[c];
                if (lay.sized_table()) {
                    bytes[c] = e.tokens >> 32;
                    e.tokens &= 0xffffffff;
                    const uint64_t fixed = lay.fixed_bytes(e.tokens, stride),
                                   ids = lay.delta ? 0 : (e.tokens + 31) / 32 * 32 * sizeof(int);
                    if (e.tokens ? bytes[c] < fixed + ids || bytes[c] % 64 ||
                                       (!lay.delta && bytes[c] != round64(fixed + ids))
                                 : bytes[c])
                        throw std::runtime_error("invalid IVF cluster size");
                } else {
                    bytes[c] = payload_size(e.tokens, stride);
                }
            }
            uint64_t next = h.data_begin, total = 0;
            // A bundle index has no inverted lists: the file's own counts (checksummed, and
            // identity-matched) must then cover exactly n tokens.
            const bool lists = index.cluster_pos_size == index.n_clusters + 1;
            // Clusters may be stored in any order (relayout_persisted_ivf), and their extents must
            // tile the data region, except for padding of less than a page before a cluster that
            // starts a page (page_aligned).
            std::vector<uint32_t> by_offset(entries.size());
            std::iota(by_offset.begin(), by_offset.end(), 0u);
            // An empty cluster shares its offset with the cluster stored after it: empty first.
            std::sort(by_offset.begin(), by_offset.end(), [&](uint32_t a, uint32_t b) {
                if (entries[a].offset != entries[b].offset)
                    return entries[a].offset < entries[b].offset;
                if ((entries[a].tokens == 0) != (entries[b].tokens == 0))
                    return entries[a].tokens == 0;
                return a < b;
            });
            for (uint32_t c : by_offset) {
                auto& e = entries[c];
                const auto n =
                    lists ? index.cluster_pos[c + 1] - index.cluster_pos[c] : size_t(e.tokens);
                if (e.tokens != n || (e.offset != next &&
                                      !(e.tokens && e.offset > next && e.offset == aligned(next))))
                    throw std::runtime_error("invalid IVF cluster extent");
                next = e.offset;
                total += n;
                auto size = bytes[c];
                if (next > h.bytes || size > h.bytes - next)
                    throw std::runtime_error("IVF cluster exceeds file");
                next += size;
            }
            if (aligned(next) != h.bytes)
                throw std::runtime_error("IVF noncanonical length");
            if (total != index.n)
                throw std::runtime_error("IVF cluster counts do not cover the index");
            if (!defer)
                activate();
        } catch (...) {
            meta = io::striped_handle();
            throw;
        }
    }

    void activate() {
        if (active)
            return;
        if (backend == ivf_backend::partition) {
            extent = io::striped_handle(path_, O_RDONLY | (direct_ ? O_DIRECT : 0));
        } else if (backend == ivf_backend::resident) {
            const uint64_t stride = h.padded / 8;
            // v3: the file's data region is used as is. v4, v5: every cluster is expanded to the v3
            // layout in memory (fp32 factors, fp16 converted and none as 1; int32 IDs), reading the
            // data region in chunks of whole clusters, so the load peak is the expanded IVF plus one
            // chunk (not plus the whole file: 155 GiB less for MS MARCO v2).
            const bool delta = lay.version != 3;
            mem.resize(entries.size());
            uint64_t total = 0;
            for (size_t c = 0; c < entries.size(); ++c) {
                mem[c] = delta ? total : entries[c].offset - h.data_begin;
                total += payload_size(entries[c].tokens, stride);
            }
            std::exception_ptr error;
            std::mutex error_mutex;
            // Validates cluster c (its stored bytes at `stored`, null when empty) once, before any
            // view is handed out, expanding it into `resident` first when delta.
            auto check = [&](size_t c, const uint8_t* stored) {
                try {
                    const auto& e = entries[c];
                    if (bytes[c] && crc(stored, bytes[c]) != e.crc)
                        throw std::runtime_error("IVF resident checksum mismatch");
                    const size_t padded = (size_t(e.tokens) + 31) / 32 * 32;
                    if (delta && e.tokens) {
                        const uint64_t fixed = lay.fixed_bytes(e.tokens, stride),
                                       codes = padded * stride;
                        uint8_t* to = resident.data() + mem[c];
                        std::memcpy(to, stored, codes);
                        ivf_cluster_view packed{stored, size_t(e.tokens), padded, size_t(stride)};
                        packed.factors_stored = lay.factors;
                        std::vector<float> f, ones;
                        expand_factors(packed, f, ones);
                        std::memcpy(to + codes, packed.factors(), padded * sizeof(float));
                        std::vector<doc_id_t> ids;
                        if (lay.delta) {
                            packed.delta_ids = stored + fixed;
                            packed.delta_bytes = bytes[c] - fixed;
                            decode_delta_ids(packed, ids);
                        } else {
                            ids.assign(reinterpret_cast<const doc_id_t*>(stored + fixed),
                                       reinterpret_cast<const doc_id_t*>(stored + fixed) + padded);
                        }
                        std::memcpy(
                            to + codes + padded * sizeof(float), ids.data(), padded * sizeof(int));
                    }
                    const size_t expanded = payload_size(e.tokens, stride);
                    ivf_cluster_view view{expanded ? resident.data() + mem[c] : nullptr,
                                          size_t(e.tokens),
                                          padded,
                                          size_t(stride)};
                    validate_buffer(view, h.docs);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!error)
                        error = std::current_exception();
                }
            };
            if (!delta) {
                io::load_timer read_step("ivf.read", h.bytes - h.data_begin);
                resident = io::byte_buffer(h.bytes - h.data_begin);
                io::bulk_read(path_, h.data_begin, resident.data(), resident.size());
                read_step.stop();
                io::load_timer check_step("ivf.check");
#pragma omp parallel for schedule(dynamic, 256)
                for (size_t c = 0; c < entries.size(); ++c)
                    check(c, resident.data() + entries[c].offset - h.data_begin);
            } else {
                resident = io::byte_buffer(total);
                // Non-empty clusters in file order, cut into chunks [first, last) of at least one
                // cluster and at most kChunk bytes of file (padding between clusters included).
                constexpr uint64_t kChunk = uint64_t(4) << 30;
                std::vector<uint32_t> order;
                order.reserve(entries.size());
                for (size_t c = 0; c < entries.size(); ++c) {
                    if (entries[c].tokens)
                        order.push_back(uint32_t(c));
                    else
                        check(c, nullptr);
                }
                std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                    return entries[a].offset < entries[b].offset;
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
                constexpr uint64_t kPage = 4096;
                io::byte_buffer chunk(widest + kPage);
                double read_ms = 0, expand_ms = 0;
                for (size_t k = 0; k + 1 < cuts.size() && !error; ++k) {
                    const uint64_t begin = entries[order[cuts[k]]].offset / kPage * kPage,
                                   end = entries[order[cuts[k + 1] - 1]].offset +
                                         bytes[order[cuts[k + 1] - 1]];
                    auto t0 = std::chrono::steady_clock::now();
                    io::bulk_read(path_, begin, chunk.data(), end - begin);
                    auto t1 = std::chrono::steady_clock::now();
#pragma omp parallel for schedule(dynamic, 64)
                    for (size_t i = cuts[k]; i < cuts[k + 1]; ++i)
                        check(order[i], chunk.data() + (entries[order[i]].offset - begin));
                    auto t2 = std::chrono::steady_clock::now();
                    read_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    expand_ms += std::chrono::duration<double, std::milli>(t2 - t1).count();
                }
                io::note_load_step("ivf.read", read_ms, h.bytes - h.data_begin);
                io::note_load_step("ivf.expand", expand_ms);
            }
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
                             bool direct,
                             bool defer,
                             const uint64_t* expected_identity)
    : state_(std::make_unique<impl>(path, index, mode, direct, defer, expected_identity)) {}

uint64_t ivf_fingerprint(const ivf_source& source) {
    return fingerprint(source);
}

void persisted_ivf::load_payload() {
    state_->activate();
}

persisted_ivf::~persisted_ivf() = default;

bool persisted_ivf::has_partition_reader() const {
    return state_->active && state_->backend == ivf_backend::partition;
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

persisted_ivf::read_extent persisted_ivf::cluster_extent(size_t cid, size_t align) const {
    const auto& s = *state_;
    const auto& e = s.entries.at(cid);
    const auto bytes = s.bytes.at(cid);
    if (!align || align > page || (align & (align - 1)) || align < 512)
        throw std::invalid_argument("IVF extent alignment must be a power of two in 512..4096");
    const auto start = e.offset / align * align;
    if (!bytes)
        return {start, 0, 0};
    return {start,
            size_t((e.offset + bytes + align - 1) / align * align - start),
            size_t(e.offset - start)};
}

void persisted_ivf::read_partition_extent(uint64_t offset,
                                          size_t bytes,
                                          unsigned char* data,
                                          size_t capacity) const {
    const auto& s = *state_;
    if (!has_partition_reader())
        throw std::logic_error("IVF partition reader unavailable");
    if (offset % page || bytes % page || capacity < bytes ||
        (bytes && (!data || reinterpret_cast<uintptr_t>(data) % page)))
        throw std::invalid_argument("IVF extent buffer size/alignment");
    if (bytes)
        io::pread_striped(s.extent.view(), data, bytes, offset);
}

ivf_cluster_view persisted_ivf::partition_view(size_t cid,
                                               uint64_t offset,
                                               const unsigned char* data,
                                               size_t bytes) const {
    const auto& s = *state_;
    const auto& e = s.entries.at(cid);
    const auto payload = s.bytes.at(cid);
    if (payload && (!data || e.offset < offset || e.offset - offset > bytes ||
                    payload > bytes - (e.offset - offset)))
        throw std::invalid_argument("IVF payload outside shared extent");
    ivf_cluster_view view{payload ? data + (e.offset - offset) : nullptr,
                          size_t(e.tokens),
                          (size_t(e.tokens) + 31) / 32 * 32,
                          size_t(s.h.padded / 8)};
    view.factors_stored = s.lay.factors;
    if (crc(view.codes(), payload) != e.crc)
        throw std::runtime_error("IVF partition checksum mismatch");
    if (s.lay.delta && payload) {
        // IDs stay delta-coded: the reader decodes them (decode_delta_ids) and checks their range
        // and order.
        const uint64_t fixed = s.lay.fixed_bytes(e.tokens, s.h.padded / 8);
        view.delta_ids = view.data + fixed;
        view.delta_bytes = payload - fixed;
    }
    if (payload)
        validate_view(view, s.h.docs);
    return view;
}

ivf_cluster_view persisted_ivf::read_partition(size_t cid,
                                               unsigned char* data,
                                               size_t capacity) const {
    const auto extent = cluster_extent(cid);
    read_partition_extent(extent.offset, extent.bytes, data, capacity);
    return partition_view(cid, extent.offset, data, extent.bytes);
}

bool persisted_ivf::has_resident_view() const {
    return state_->active && state_->backend == ivf_backend::resident;
}

ivf_cluster_view persisted_ivf::resident_view(size_t cid) const {
    const auto& s = *state_;
    if (!has_resident_view())
        throw std::logic_error("resident IVF view unavailable");
    const auto& e = s.entries.at(cid);
    return {e.tokens ? s.resident.data() + s.mem.at(cid) : nullptr,
            size_t(e.tokens),
            (size_t(e.tokens) + 31) / 32 * 32,
            size_t(s.h.padded / 8)};
}

void persisted_ivf::read_cluster(size_t cid, ivf_cluster_buffer& buffer) const {
    auto& s = *state_;
    if (!s.active)
        throw std::logic_error("IVF payload not activated");
    const auto& e = s.entries.at(cid);
    buffer.tokens = e.tokens;
    buffer.padded_tokens = (e.tokens + 31) / 32 * 32;
    buffer.code_stride = s.h.padded / 8;
    const size_t bytes = payload_size(e.tokens, buffer.code_stride);
    buffer.bytes.resize(bytes);
    if (!bytes)
        return;
    if (s.backend == ivf_backend::partition)
        throw std::logic_error("partition backend requires owned extent handle");
    std::memcpy(buffer.bytes.data(), s.resident.data() + s.mem.at(cid), bytes);
    // v4, v5: the stored checksum covers the stored payload, which was verified when it was
    // expanded at load.
    if (s.lay.version == 3 && crc(buffer.bytes.data(), bytes) != e.crc)
        throw std::runtime_error("IVF cluster checksum mismatch");
    validate_buffer(buffer, s.h.docs);
}

ivf_file_info persisted_ivf::info() const {
    const auto& h = state_->h;
    const auto& lay = state_->lay;
    return {h.clusters,
            h.n,
            h.bytes - h.data_begin,
            h.bytes,
            h.identity,
            lay.factors,
            lay.delta,
            lay.version};
}

size_t persisted_ivf::resident_payload_bytes() const {
    return state_->resident.size();
}

size_t persisted_ivf::cluster_tokens(size_t c) const {
    return state_->entries.at(c).tokens;
}

uint64_t persisted_ivf::instance_id() const {
    return state_->id;
}
}  // namespace mars::storage
