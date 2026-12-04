// The flat tier (see flat_store.hpp): the file format, building and relayout, opening and
// validation, and the refinement scoring of records in DRAM, read from SSD, or gathered from the
// DRAM-resident IVF.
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
#include "kernels/refine/one_bit_vnni.hpp"
#include "kernels/refine/refine_tables.hpp"
#include "kernels/rerank/residual.hpp"
#include "kernels/signs/unpack_signs.hpp"
#include "search/index.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "storage/ivf_lookup.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::search {
namespace {
constexpr uint64_t page_bytes = 4096;
// Formats v3 and v4 share this magic; their identities are block_hash values. Files of older
// formats must be rebuilt.
constexpr char magic[8] = {'C', 'H', 'F', 'L', 'A', 'T', '0', '3'};

uint64_t align_page(uint64_t n) {
    return (n + page_bytes - 1) / page_bytes * page_bytes;
}

// The header, in page 0, with native little-endian fields (index_identity defines the hashes).
// The record offset table starts at page 1.
struct header {
    char magic[8];
    uint64_t version = 3, n = 0, d = 0, padded = 0, docs = 0, signs = 0, mapping = 0, rotation = 0;
    uint64_t stride = 0, records_begin = 0, file_end = 0, ivf_identity = 0;
    // Record format. 0: FastScan blocks of 32 tokens, then 32 x blocks factors. 8: token-major
    // sign codes (stride bytes per token, as the index stores them) for ceil(len / 8) x 8 tokens,
    // then as many factors, padding zero; denser pages, scored without the 32-token padding.
    uint64_t block = 0;
    // Format v4: how the factors (scales) are stored, as storage::factor_format (0 fp32, 1 fp16,
    // 2 none: the record holds only the sign codes and the refinement uses 1), and the feature
    // bits a reader must know (2 fp16, 4 no scales). v3 files lack both fields and store fp32.
    uint64_t scales = 0, required_features = 0;
};

constexpr uint64_t feature_fp16_scales = 2, feature_no_scales = 4;

uint64_t features_of(uint64_t scales) {
    return scales == 1 ? feature_fp16_scales : scales == 2 ? feature_no_scales : 0;
}

// Checks a header read from a file (v3 or v4) and gives v3 its fp32 scales.
void check_header(header& h) {
    if (std::memcmp(h.magic, magic, 8) || (h.version != 3 && h.version != 4))
        throw std::runtime_error("expected disk flat format v3 or v4 (rebuild older files)");
    if (h.version == 3) {
        h.scales = h.required_features = 0;
        return;
    }
    if (h.required_features & ~(feature_fp16_scales | feature_no_scales))
        throw std::runtime_error("disk flat file needs features this reader lacks");
    if (h.scales > 2 || h.required_features != features_of(h.scales))
        throw std::runtime_error("invalid disk flat scale format");
}

static_assert(sizeof(header) <= page_bytes);

struct file {
    int fd;

    file(const std::string& path, int flags) : fd(open(path.c_str(), flags, 0644)) {
        if (fd < 0)
            throw std::system_error(errno, std::generic_category(), path);
    }

    ~file() { close(fd); }
};

void read_at(int fd, void* data, size_t bytes, uint64_t offset) {
    auto* p = static_cast<char*>(data);
    while (bytes) {
        auto n = pread(fd, p, bytes, offset);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("disk flat read failed/truncated");
        p += n;
        bytes -= size_t(n);
        offset += uint64_t(n);
    }
}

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

// Placement names: aligned (or page) keeps a record of up to a page within one page; compact (or
// packed) does not.
bool aligned_placement(const std::string& placement) {
    if (placement == "aligned" || placement == "page")
        return true;
    if (placement == "compact" || placement == "packed")
        return false;
    throw std::invalid_argument("disk flat placement must be aligned or compact: " + placement);
}

size_t blocks_of(size_t tokens) {
    return (tokens + 31) / 32;
}

// Token slots a record holds: its tokens padded to the format's block (32 when block is 0).
size_t slots_of(size_t tokens, uint64_t block) {
    const size_t b = block ? size_t(block) : 32;
    return (tokens + b - 1) / b * b;
}

// Bytes of a record of `tokens` (FastScan fp32 records by default).
size_t bytes_of(size_t tokens,
                size_t stride,
                uint64_t block = 0,
                size_t scale_bytes = sizeof(float)) {
    return slots_of(tokens, block) * (stride + scale_bytes);
}

size_t scale_bytes(uint64_t scales) {
    return storage::factor_bytes(storage::factor_format(scales));
}

// A record's bytes in the file's format.
size_t record_size(const header& h, size_t tokens) {
    return bytes_of(tokens, h.stride, h.block, scale_bytes(h.scales));
}

// Writes `tokens` scales at `out` in format `scales`: fp32, fp16 rounded to nearest, or nothing.
void put_scales(const float* factors, size_t tokens, uint64_t scales, uint8_t* out) {
    if (scales == 0) {
        std::memcpy(out, factors, tokens * sizeof(float));
    } else if (scales == 1) {
        for (size_t i = 0; i < tokens; ++i) {
            const uint16_t half = _cvtss_sh(factors[i], _MM_FROUND_TO_NEAREST_INT);
            std::memcpy(out + 2 * i, &half, 2);
        }
    }
}

// Reads `tokens` scales stored at `in` in format `scales` into `out` (none: 1).
void get_scales(const uint8_t* in, size_t tokens, uint64_t scales, float* out) {
    if (scales == 0) {
        std::memcpy(out, in, tokens * sizeof(float));
    } else if (scales == 1) {
        for (size_t i = 0; i < tokens; ++i) {
            uint16_t half;
            std::memcpy(&half, in + 2 * i, 2);
            out[i] = _cvtsh_ss(half);
        }
    } else {
        std::fill(out, out + tokens, 1.0f);
    }
}

// Record view for the refinement kernel: blocks start at the document's first token.
struct record_view {
    const uint8_t* codes;
    const float* scales;
    size_t stride;

    const uint8_t* batch_codes(size_t b) const { return codes + b * 32 * stride; }

    const float* factors() const { return scales; }
};

// Token-major record (block 8): `codes` (tokens x stride sign bytes) and `factors`, padding zero.
void encode_signs(const uint8_t* codes,
                  const float* factors,
                  size_t tokens,
                  size_t stride,
                  uint64_t block,
                  uint64_t scales,
                  uint8_t* out) {
    const size_t slots = slots_of(tokens, block);
    std::memset(out, 0, bytes_of(tokens, stride, block, scale_bytes(scales)));
    std::memcpy(out, codes, tokens * stride);
    put_scales(factors, tokens, scales, out + slots * stride);
}

// A FastScan (32-token) record from token-major `codes`; its padding must be zero.
void encode_fastscan(size_t padded_dim,
                     const uint8_t* codes,
                     const float* factors,
                     size_t tokens,
                     uint64_t scales,
                     uint8_t* out) {
    const size_t stride = padded_dim / 8, blocks = blocks_of(tokens);
    for (size_t b = 0; b < blocks; ++b)
        rabitq::fastscan::pack_codes(padded_dim,
                                     codes + b * 32 * stride,
                                     std::min<size_t>(32, tokens - b * 32),
                                     out + b * 32 * stride);
    put_scales(factors, tokens, scales, out + blocks * 32 * stride);
}

// Encodes doc's record into `out`, which must be zeroed (the record's padding).
void encode(const mvr_index& index, size_t doc, uint8_t* out, uint64_t block, uint64_t scales) {
    const size_t stride = index.padded_dim / 8, first = size_t(index.doc_offsets[doc]),
                 tokens = index.doc_len(doc);
    const auto* codes =
        reinterpret_cast<const uint8_t*>(index.one_bit_codes.data() + first * stride);
    if (block)
        encode_signs(
            codes, index.one_bit_factors.data() + first, tokens, stride, block, scales, out);
    else
        encode_fastscan(
            index.padded_dim, codes, index.one_bit_factors.data() + first, tokens, scales, out);
}
}  // namespace

void build_disk_flat(const mvr_index& index,
                     const std::string& output,
                     const std::vector<uint32_t>* order,
                     const flat_build_options& options) {
    if (std::filesystem::exists(output) || std::filesystem::exists(output + ".partial"))
        throw std::runtime_error("refusing to overwrite disk flat artifact");
    if (index.one_bit_factors.size() != index.n)
        throw std::invalid_argument("disk flat needs the index's 1-bit factors");
    const auto id = index_identity(index);
    header h;
    std::memcpy(h.magic, magic, 8);
    h.n = id[0];
    h.d = id[1];
    h.padded = id[2];
    h.docs = id[3];
    h.signs = id[4];
    h.mapping = id[5];
    h.rotation = id[6];
    h.stride = index.padded_dim / 8;
    if (options.block != 32 && options.block != 8)
        throw std::invalid_argument("disk flat token block must be 32 or 8");
    h.block = options.block == 32 ? 0 : options.block;
    h.scales = uint64_t(storage::parse_factor_format(options.scales));
    h.required_features = features_of(h.scales);
    h.version = h.scales ? 4 : 3;
    // Zero when the index has no complete IVF (then the flat file cannot vouch for one).
    try {
        h.ivf_identity = storage::ivf_fingerprint(index);
    } catch (const std::invalid_argument&) {
        h.ivf_identity = 0;
    }
    h.records_begin = align_page(page_bytes + h.docs * sizeof(uint64_t));
    std::vector<uint64_t> offsets(h.docs, 0);
    uint64_t position = h.records_begin;
    const bool aligned = aligned_placement(options.placement);
    std::vector<uint32_t> sequence(h.docs);  // documents in file order
    if (order) {
        if (order->size() != h.docs)
            throw std::invalid_argument("disk flat placement must list every document");
        std::vector<bool> seen(h.docs, false);
        for (uint32_t doc : *order) {
            if (doc >= h.docs || seen[doc])
                throw std::invalid_argument("disk flat placement is not a permutation");
            seen[doc] = true;
        }
        sequence = *order;
    } else
        std::iota(sequence.begin(), sequence.end(), 0u);
    // Records in file order. Aligned placement moves a record of up to a page that would cross a
    // page boundary to the next page. Empty documents get no record (offset 0).
    for (uint32_t doc : sequence) {
        const size_t bytes = record_size(h, index.doc_len(doc));
        if (!bytes)
            continue;
        if (aligned && bytes <= page_bytes &&
            position / page_bytes != (position + bytes - 1) / page_bytes)
            position = align_page(position);
        offsets[doc] = position;
        position += bytes;
    }
    h.file_end = align_page(position);
    const auto partial = output + ".partial";
    {
        file out(partial, O_WRONLY | O_CREAT | O_EXCL);
        std::vector<uint8_t> page(page_bytes, 0);
        std::memcpy(page.data(), &h, sizeof(h));
        write_at(out.fd, page.data(), page.size(), 0);
        write_at(out.fd, offsets.data(), offsets.size() * sizeof(uint64_t), page_bytes);
        // Encode the records in chunks of consecutive records in file order, about
        // options.chunk_bytes of file each, each chunk in parallel.
        const uint64_t chunk_bytes = options.chunk_bytes;
        std::vector<uint8_t> buffer;
        size_t first = 0;
        while (first < h.docs) {
            while (first < h.docs && !offsets[sequence[first]])
                ++first;
            if (first == h.docs)
                break;
            const uint32_t doc = sequence[first];
            const uint64_t begin = offsets[doc] / page_bytes * page_bytes;
            size_t last = first;
            uint64_t end = offsets[doc] + record_size(h, index.doc_len(doc));
            for (size_t next = first + 1; next < h.docs; ++next) {
                const uint32_t nd = sequence[next];
                if (!offsets[nd]) {
                    last = next;
                    continue;
                }
                const uint64_t next_end = offsets[nd] + record_size(h, index.doc_len(nd));
                // A chunk ends only before a record on a later page than its last byte, so no page
                // is written by two chunks.
                if (next_end - begin > chunk_bytes &&
                    offsets[nd] / page_bytes != (end - 1) / page_bytes)
                    break;
                last = next;
                end = next_end;
            }
            buffer.assign(size_t(align_page(end) - begin), 0);
            std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 1024)
            for (size_t i = first; i <= last; ++i) {
                const uint32_t d = sequence[i];
                if (!offsets[d])
                    continue;
                try {
                    encode(index, d, buffer.data() + (offsets[d] - begin), h.block, h.scales);
                } catch (...) {
#pragma omp critical
                    if (!error)
                        error = std::current_exception();
                }
            }
            if (error)
                std::rethrow_exception(error);
            write_at(out.fd, buffer.data(), buffer.size(), begin);
            first = last + 1;
        }
        if (ftruncate(out.fd, off_t(h.file_end)))
            throw std::system_error(errno, std::generic_category(), "ftruncate disk flat");
        if (fsync(out.fd))
            throw std::system_error(errno, std::generic_category(), "fsync disk flat");
    }
    std::filesystem::rename(partial, output);
}

flat_build_options flat_layout_options(const std::string& name, std::string* canonical) {
    static const std::pair<const char*, const char*> older[] = {{"page", "32-aligned"},
                                                                {"packed", "32-compact"},
                                                                {"page8", "8-aligned"},
                                                                {"packed8", "8-compact"}};
    std::string n = name;
    flat_build_options o;
    // A -fp16 or -nofactor suffix: how the records store their scales.
    for (const auto& [suffix, scales] :
         {std::pair<std::string, const char*>{"-fp16", "fp16"}, {"-nofactor", "none"}})
        if (n.size() > suffix.size() && n.ends_with(suffix)) {
            n.resize(n.size() - suffix.size());
            o.scales = scales;
        }
    for (const auto& [from, to] : older)
        if (n == from)
            n = to;
    if (n == "32-aligned" || n == "32-compact" || n == "8-aligned" || n == "8-compact") {
        o.block = n[0] == '8' ? 8 : 32;
        o.placement = n.substr(n.find('-') + 1);
    } else {
        throw std::invalid_argument(
            "flat layout must be 32-aligned, 32-compact, 8-aligned or 8-compact (or page, "
            "packed, page8, packed8), optionally with -fp16 or -nofactor: " +
            name);
    }
    if (canonical)
        *canonical = n + (o.scales == "fp16" ? "-fp16" : o.scales == "none" ? "-nofactor" : "");
    return o;
}

io::byte_buffer flat_image(const mvr_index& index,
                           const std::vector<uint32_t>& order,
                           const flat_build_options& options,
                           const std::array<uint64_t, 7>& id,
                           uint64_t ivf_identity) {
    if (index.one_bit_factors.size() != index.n)
        throw std::invalid_argument("disk flat needs the index's 1-bit factors");
    if (options.block != 32 && options.block != 8)
        throw std::invalid_argument("disk flat token block must be 32 or 8");
    // build_disk_flat's header and placement, with relayout_disk_flat's record format.
    header h;
    std::memcpy(h.magic, magic, 8);
    h.n = id[0];
    h.d = id[1];
    h.padded = id[2];
    h.docs = id[3];
    h.signs = id[4];
    h.mapping = id[5];
    h.rotation = id[6];
    h.stride = index.padded_dim / 8;
    h.ivf_identity = ivf_identity;
    h.records_begin = align_page(page_bytes + h.docs * sizeof(uint64_t));
    h.block = options.block == 32 ? 0 : options.block;
    h.scales = uint64_t(storage::parse_factor_format(options.scales));
    h.required_features = features_of(h.scales);
    h.version = h.scales ? 4 : 3;
    if (order.size() != h.docs)
        throw std::invalid_argument("disk flat placement must list every document");
    std::vector<bool> seen(h.docs, false);
    for (uint32_t doc : order) {
        if (doc >= h.docs || seen[doc])
            throw std::invalid_argument("disk flat placement is not a permutation");
        seen[doc] = true;
    }
    const bool aligned = aligned_placement(options.placement);
    std::vector<uint64_t> offsets(h.docs, 0);
    uint64_t position = h.records_begin;
    for (uint32_t doc : order) {
        const size_t bytes = record_size(h, index.doc_len(doc));
        if (!bytes)
            continue;
        if (aligned && bytes <= page_bytes &&
            position / page_bytes != (position + bytes - 1) / page_bytes)
            position = align_page(position);
        offsets[doc] = position;
        position += bytes;
    }
    h.file_end = align_page(position);
    io::byte_buffer image(h.file_end);
    uint8_t* out = image.data();
    const size_t pages = h.file_end / page_bytes;
#pragma omp parallel for schedule(static)
    for (size_t p = 0; p < pages; ++p)
        std::memset(out + p * page_bytes, 0, page_bytes);
    std::memcpy(out, &h, sizeof(h));
    std::memcpy(out + page_bytes, offsets.data(), offsets.size() * sizeof(uint64_t));
    std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 4096)
    for (size_t doc = 0; doc < h.docs; ++doc) {
        if (!offsets[doc])
            continue;
        try {
            encode(index, doc, out + offsets[doc], h.block, h.scales);
        } catch (...) {
#pragma omp critical
            if (!error)
                error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
    return image;
}

void relayout_disk_flat(const mvr_index& index,
                        const std::string& source,
                        const std::string& output,
                        const std::vector<uint32_t>& order,
                        const flat_build_options& options) {
    if (std::filesystem::exists(output) || std::filesystem::exists(output + ".partial"))
        throw std::runtime_error("refusing to overwrite disk flat artifact");
    if (options.block != 32 && options.block != 8)
        throw std::invalid_argument("disk flat token block must be 32 or 8");
    file in(source, O_RDONLY);
    header src;
    read_at(in.fd, &src, sizeof(src), 0);
    check_header(src);
    if (src.docs != index.num_docs || order.size() != src.docs)
        throw std::invalid_argument("disk flat placement must list every document of the index");
    const bool aligned = aligned_placement(options.placement);
    header h = src;  // the output: same identity, possibly another record format
    h.block = options.block == 32 ? 0 : options.block;
    h.scales = uint64_t(storage::parse_factor_format(options.scales));
    h.required_features = features_of(h.scales);
    h.version = h.scales ? 4 : 3;
    if (h.scales != src.scales && src.scales != 0 && h.scales != 2)
        throw std::invalid_argument(
            "disk flat scales stored as fp16 or none cannot be rewritten as fp32 or fp16");
    std::vector<uint64_t> old_offsets(h.docs), offsets(h.docs, 0);
    read_at(in.fd, old_offsets.data(), h.docs * sizeof(uint64_t), page_bytes);
    std::vector<bool> seen(h.docs, false);
    for (uint32_t doc : order) {
        if (doc >= h.docs || seen[doc])
            throw std::invalid_argument("disk flat placement is not a permutation");
        seen[doc] = true;
    }
    uint64_t position = h.records_begin;
    for (uint32_t doc : order) {
        const size_t bytes = record_size(h, index.doc_len(doc));
        if (!bytes)
            continue;
        if (aligned && bytes <= page_bytes &&
            position / page_bytes != (position + bytes - 1) / page_bytes)
            position = align_page(position);
        offsets[doc] = position;
        position += bytes;
    }
    h.file_end = align_page(position);
    std::vector<uint8_t> input(size_t(std::filesystem::file_size(source))),
        buffer(size_t(h.file_end), 0);
    read_at(in.fd, input.data(), input.size(), 0);
    std::memcpy(buffer.data(), &h, sizeof(h));
    std::memcpy(buffer.data() + page_bytes, offsets.data(), offsets.size() * sizeof(uint64_t));
    const size_t stride = h.stride;
    std::exception_ptr error;
#pragma omp parallel
    {
        std::vector<uint8_t> codes;  // token-major signs when transcoding
        std::vector<float> factors;
#pragma omp for schedule(dynamic, 4096)
        for (size_t doc = 0; doc < h.docs; ++doc) {
            if (!offsets[doc])
                continue;
            const size_t tokens = index.doc_len(doc);
            const uint8_t* from = input.data() + old_offsets[doc];
            uint8_t* to = buffer.data() + offsets[doc];
            if (src.block == h.block && src.scales == h.scales) {
                std::memcpy(to, from, record_size(h, tokens));
                continue;
            }
            try {
                codes.assign(blocks_of(tokens) * 32 * stride, 0);
                factors.resize(tokens);
                const size_t src_slots = slots_of(tokens, src.block);
                if (src.block)  // token-major source
                    std::memcpy(codes.data(), from, tokens * stride);
                else  // FastScan source
                    kernels::unpack_packed_signs(from, stride, 0, tokens, codes.data());
                get_scales(from + src_slots * stride, tokens, src.scales, factors.data());
                if (h.block)
                    encode_signs(
                        codes.data(), factors.data(), tokens, stride, h.block, h.scales, to);
                else
                    encode_fastscan(
                        index.padded_dim, codes.data(), factors.data(), tokens, h.scales, to);
            } catch (...) {
#pragma omp critical
                if (!error)
                    error = std::current_exception();
            }
        }
    }
    if (error)
        std::rethrow_exception(error);
    const auto partial = output + ".partial";
    {
        file out(partial, O_WRONLY | O_CREAT | O_EXCL);
        write_at(out.fd, buffer.data(), buffer.size(), 0);
        if (fsync(out.fd))
            throw std::system_error(errno, std::generic_category(), "fsync disk flat");
    }
    std::filesystem::rename(partial, output);
}

// Records gathered from the IVF: one gather arena per fetch slot for the whole team.
struct ivf_gather_arenas {
    std::array<io::byte_buffer, 8> slots;
};

// A bucket's first position in the lookup index's padded position space, and its payload in the
// DRAM-resident IVF.
struct ivf_bucket_source {
    uint64_t start = 0;
    const uint8_t* codes = nullptr;
    const float* factors = nullptr;
};

// How many tokens ahead gather() prefetches a token's source block and factor.
constexpr size_t gather_prefetch_tokens = 16;

struct flat_store::impl {
    const mvr_index& index;
    header h;
    std::vector<uint64_t> offsets;
    // The O_DIRECT tier file: one file, or its stripes (io/striped_file.hpp).
    std::unique_ptr<io::striped_handle> direct;
    std::string path;
    io::byte_buffer resident;  // the whole file after load_resident()
    io::fetch_config fetch;
    // O_DIRECT read granularity; use_fetch resolves it on the descriptor.
    size_t align = page_bytes;
    kernels::refine_kernel refine = kernels::refine_kernel::fastscan;
    size_t refine_query_bits = 16;
    std::shared_ptr<const storage::persisted_ivf> ivf;  // use_ivf
    std::shared_ptr<const storage::ivf_lookup> lookup;
    std::vector<ivf_bucket_source> buckets;
    // use_refine: records in DRAM are prefetched this many candidates ahead.
    size_t refine_prefetch = 0;
    // The documents with a record, sorted by record offset (page_mates), built once.
    mutable std::once_flag by_offset_once;
    mutable std::vector<uint32_t> by_offset;

    impl(const std::string& file_path, const mvr_index& source, verify mode)
        : index(source), path(file_path) {
        io::striped_handle in(path, O_RDONLY);
        io::pread_striped(in.view(), &h, sizeof(h), 0);
        check_header(h);
        const auto id = mode == verify::full ? index_identity(index) : index_shape_identity(index);
        if (h.n != id[0] || h.d != id[1] || h.padded != id[2] || h.docs != id[3] ||
            (mode == verify::full && h.signs != id[4]) || h.mapping != id[5] ||
            h.rotation != id[6] || h.stride != index.padded_dim / 8)
            throw std::runtime_error("disk flat store/index identity mismatch");
        // Stripes may pad their last unit, so only an unstriped file must match exactly.
        if (in.size() < h.file_end || h.file_end % page_bytes ||
            (!in.view().striped() && in.size() != h.file_end))
            throw std::runtime_error("disk flat file length mismatch");
        offsets.resize(h.docs);
        io::pread_striped(in.view(), offsets.data(), offsets.size() * sizeof(uint64_t), page_bytes);
        for (size_t doc = 0; doc < h.docs; ++doc) {
            const size_t bytes = record_size(h, index.doc_len(doc));
            if (!bytes)
                continue;
            if (offsets[doc] < h.records_begin || offsets[doc] > h.file_end ||
                bytes > h.file_end - offsets[doc])
                throw std::runtime_error("disk flat record extent exceeds file");
        }
#ifdef O_DIRECT
        direct = std::make_unique<io::striped_handle>(path, O_RDONLY | O_DIRECT);
#else
        throw std::runtime_error("O_DIRECT unavailable");
#endif
    }

    void check(size_t doc) const {
        if (doc >= h.docs)
            throw std::out_of_range("disk flat document");
    }

    // A record's scales as fp32 for the kernels: stored fp32 ones in place, otherwise converted
    // from fp16, or 1 when none are stored, into `out`. `out` holds blocks_of(tokens) x 32
    // entries, zero past `tokens` as in stored fp32 records.
    const float* scales_of(const uint8_t* record, size_t tokens, float* out) const {
        const uint8_t* at = record + slots_of(tokens, h.block) * h.stride;
        if (!h.scales)
            return reinterpret_cast<const float*>(at);
        std::fill(out + tokens, out + blocks_of(tokens) * 32, 0.0f);
        get_scales(at, tokens, h.scales, out);
        return out;
    }

    // Writes the record of `doc` gathered from the IVF. Token t's nibbles move from its lane in
    // its IVF bucket's FastScan block to lane t % 32 of block t / 32, and its factor to slot t;
    // padding stays zero. Lane l sits in byte 2 x (l % 8) + (l % 16) / 8 of each 16-byte nibble
    // group, in the high nibble for l >= 16. The copy is scalar, with the source block and factor
    // of the token gather_prefetch_tokens ahead prefetched.
    void gather(size_t doc, uint8_t* out) const {
        const size_t tokens = index.doc_len(doc), stride = h.stride, blocks = blocks_of(tokens);
        if (!tokens)
            return;
        std::memset(out, 0, bytes_of(tokens, stride));
        auto* factors = reinterpret_cast<float*>(out + blocks * 32 * stride);
        const uint32_t* position = lookup->positions() + size_t(index.doc_offsets[doc]);
        const size_t block_bytes = 32 * stride;
        auto source = [&](size_t t, const float*& factor) {
            const uint32_t p = position[t];
            const auto& b = buckets[lookup->bucket_of(p)];
            const size_t at = size_t(p - b.start);
            factor = b.factors + at;
            return std::pair<const uint8_t*, size_t>(b.codes + (at & ~size_t(31)) * stride,
                                                     at & 31);
        };
        // Prefetches token t's source block, one hint per 64-byte line, and its factor toward L1
        // (_MM_HINT_T0). Hints only: they never fault.
        auto prefetch = [&](size_t t) {
            const float* factor;
            const auto [block, lane] = source(t, factor);
            (void)lane;
            for (size_t offset = 0; offset < block_bytes; offset += 64)
                _mm_prefetch(reinterpret_cast<const char*>(block + offset), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(factor), _MM_HINT_T0);
        };
        for (size_t t = 0; t < std::min(tokens, gather_prefetch_tokens); ++t)
            prefetch(t);
        for (size_t t = 0; t < tokens; ++t) {
            if (t + gather_prefetch_tokens < tokens)
                prefetch(t + gather_prefetch_tokens);
            const float* factor;
            const auto [src, lane] = source(t, factor);
            const size_t d = t % 32;
            const size_t from = 2 * (lane % 8) + (lane % 16) / 8, to = 2 * (d % 8) + (d % 16) / 8;
            const unsigned shift = lane >= 16 ? 4 : 0, put = d >= 16 ? 4 : 0;
            uint8_t* dst = out + (t / 32) * block_bytes;
            // 2 x stride groups of 16 bytes: the low, then the high nibbles of each code byte.
            for (size_t g = 0; g < 2 * stride; ++g) {
                const size_t base = g * 16;
                dst[base + to] |= uint8_t(((src[base + from] >> shift) & 15) << put);
            }
            factors[t] = *factor;
        }
    }
};

flat_store::flat_store(const std::string& path, const mvr_index& index, verify mode)
    : state_(std::make_unique<impl>(path, index, mode)) {}

uint64_t flat_store::signs_identity() const {
    return state_->h.signs;
}

void flat_store::load_resident() {
    auto& s = *state_;
    if (!s.resident.empty())
        return;
    io::load_timer step("flat.read", s.h.file_end);
    io::byte_buffer bytes(s.h.file_end);
    io::bulk_read(s.path, 0, bytes.data(), bytes.size());
    s.resident = std::move(bytes);
}

bool flat_store::resident() const {
    return !state_->resident.empty();
}

const uint8_t* flat_store::resident_record(size_t doc) const {
    const auto& s = *state_;
    s.check(doc);
    if (s.resident.empty())
        throw std::logic_error("disk flat file is not resident");
    return record_size(s.h, s.index.doc_len(doc)) ? s.resident.data() + s.offsets[doc] : nullptr;
}

void flat_store::use_ivf(std::shared_ptr<const storage::persisted_ivf> ivf,
                         std::shared_ptr<const storage::ivf_lookup> lookup) {
    auto& s = *state_;
    if (!ivf || !lookup)
        throw std::invalid_argument("the IVF flat source needs the IVF and its lookup index");
    if (!ivf->has_resident_view())
        throw std::invalid_argument(
            "the IVF flat source needs the IVF resident (ivf backend resident)");
    if (!s.resident.empty())
        throw std::logic_error("disk flat store is already resident");
    if (s.h.block)  // gathered records are FastScan blocks, and scoring follows the file's format
        throw std::invalid_argument("the IVF flat source needs a FastScan (32-token) flat file");
    const auto info = ivf->info();
    // Gathered records hold the IVF's fp32 factors.
    if (s.h.scales || info.factors != storage::factor_format::fp32)
        throw std::invalid_argument(
            "the IVF flat source needs fp32 factors in both the IVF and the flat file");
    if (!s.h.ivf_identity || info.index_identity != s.h.ivf_identity)
        throw std::invalid_argument(
            "the IVF is not the one this flat file was built with (fingerprint mismatch)");
    if (lookup->ivf_identity() != info.index_identity || lookup->buckets() != info.clusters)
        throw std::invalid_argument("the IVF lookup index was built for another IVF");
    if (lookup->tokens() != s.h.n || s.index.doc_offsets.size() != s.h.docs + 1 ||
        size_t(s.index.doc_offsets.back()) != s.h.n)
        throw std::invalid_argument("the IVF lookup index does not cover the documents' tokens");
    std::vector<ivf_bucket_source> buckets(info.clusters);
    std::vector<const int*> doc_ids(info.clusters);
    for (size_t c = 0; c < buckets.size(); ++c) {
        const auto view = ivf->resident_view(c);
        if (view.tokens && view.code_stride != s.h.stride)
            throw std::invalid_argument("IVF and flat code widths differ");
        buckets[c] = {lookup->bucket_start(c), view.codes(), view.factors()};
        doc_ids[c] = view.doc_ids();
    }
    // Every token's IVF position carries its document.
    std::atomic<bool> bad{false};
    const auto& ptrs = s.index.doc_offsets;
#pragma omp parallel for schedule(dynamic, 4096)
    for (size_t doc = 0; doc < s.h.docs; ++doc) {
        for (size_t g = size_t(ptrs[doc]); g < size_t(ptrs[doc + 1]); ++g) {
            const uint32_t p = lookup->position(g);
            const size_t c = lookup->bucket_of(p);
            if (doc_ids[c][p - buckets[c].start] != int(doc)) {
                bad.store(true, std::memory_order_relaxed);
                break;
            }
        }
    }
    if (bad)
        throw std::invalid_argument(
            "the IVF lookup index maps tokens to another document's IVF entries");
    s.ivf = std::move(ivf);
    s.lookup = std::move(lookup);
    s.buckets = std::move(buckets);
}

bool flat_store::ivf_source() const {
    return state_->ivf != nullptr;
}

void flat_store::gather_record(size_t doc, uint8_t* output) const {
    const auto& s = *state_;
    s.check(doc);
    if (!s.ivf)
        throw std::logic_error("disk flat store has no IVF source");
    s.gather(doc, output);
}

size_t flat_store::lookup_bytes() const {
    return state_->lookup
               ? state_->lookup->memory_bytes() + state_->buckets.size() * sizeof(ivf_bucket_source)
               : 0;
}

bool flat_store::reads() const {
    return state_->resident.empty() && !state_->ivf;
}

size_t flat_store::resident_bytes() const {
    return state_->resident.size();
}

uint64_t flat_store::ivf_identity() const {
    return state_->h.ivf_identity;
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

void flat_store::use_refine(kernels::refine_kernel kernel, size_t query_bits, size_t prefetch) {
    state_->refine_prefetch = prefetch;
    if (query_bits != 8 && query_bits != 16)
        throw std::invalid_argument("refine query bits must be 8 or 16");
    if (kernel == kernels::refine_kernel::rabitq_lut && query_bits != 8)
        throw std::invalid_argument("refine kernel rabitq-lut needs refine query bits 8");
    if (kernel == kernels::refine_kernel::amx && !kernels::residual_amx_available())
        throw std::invalid_argument("refine kernel amx: AMX-INT8 is not available on this CPU");
    if (kernel == kernels::refine_kernel::vnni && !kernels::residual_vnni_available())
        throw std::invalid_argument(
            "refine kernel vnni: AVX-512 VNNI is not available on this CPU");
    state_->refine = kernel;
    state_->refine_query_bits = query_bits;
}

size_t flat_store::record_bytes(size_t doc) const {
    state_->check(doc);
    return record_size(state_->h, state_->index.doc_len(doc));
}

float flat_store::score_record(size_t doc,
                               const uint8_t* record,
                               const kernels::refine_tables& tables,
                               const query_object* queries,
                               size_t nq) const {
    const auto& s = *state_;
    s.check(doc);
    const size_t tokens = s.index.doc_len(doc);
    if (!tokens)
        return -std::numeric_limits<float>::infinity();
    if (!record)
        throw std::invalid_argument("missing disk flat record");
    // AMX: straight from the record's FastScan blocks or token-major codes, and its factors.
    if (tables.amx) {
        // No scales stored: null factors select the AMX kernels' constant-factor path (integer
        // maxima, the same scores as factors of 1).
        thread_local std::vector<float> converted;
        if (s.h.scales == 1 && converted.size() < blocks_of(tokens) * 32)
            converted.resize(blocks_of(tokens) * 32);
        const float* factors =
            s.h.scales == 2 ? nullptr : s.scales_of(record, tokens, converted.data());
        // 8-token records with query rows: document tokens as tile rows, the fastest form, with
        // the same scores bit for bit as the 32-token FastScan kernel.
        if (s.h.block && tables.has_rows)
            return kernels::one_bit_maxsim_amx(
                tables.rows, reinterpret_cast<const uint64_t*>(record), factors, tokens);
        return s.h.block
                   ? kernels::fastscan_amx::maxsim_signs(tables.tiles, record, tokens, factors)
                   : kernels::fastscan_amx::maxsim(tables.tiles, record, tokens, factors);
    }
    // VNNI: the AMX kernel's scores, from token-major codes or FastScan blocks.
    if (tables.vnni) {
        thread_local std::vector<float> converted;
        if (s.h.scales == 1 && converted.size() < blocks_of(tokens) * 32)
            converted.resize(blocks_of(tokens) * 32);
        const float* factors =
            s.h.scales == 2 ? nullptr : s.scales_of(record, tokens, converted.data());
        return s.h.block
                   ? kernels::one_bit_maxsim_vnni(tables.rows, record, factors, tokens)
                   : kernels::one_bit_maxsim_vnni_blocks(tables.rows, record, factors, tokens);
    }
    if (tables.luts.size() != nq)
        throw std::invalid_argument("refine tables do not match the query");
    thread_local std::vector<float> converted;
    if (s.h.scales && converted.size() < blocks_of(tokens) * 32)
        converted.resize(blocks_of(tokens) * 32);
    const float* factors = s.scales_of(record, tokens, converted.data());
    // The FastScan table kernels: pack a token-major record into 32-token blocks first.
    if (s.h.block) {
        thread_local aligned_vector_64<uint8_t> packed;
        const size_t stride = s.h.stride, blocks = blocks_of(tokens);
        packed.assign(bytes_of(tokens, stride), 0);
        for (size_t b = 0; b < blocks; ++b)
            rabitq::fastscan::pack_codes(s.index.padded_dim,
                                         record + b * 32 * stride,
                                         std::min<size_t>(32, tokens - b * 32),
                                         packed.data() + b * 32 * stride);
        std::memcpy(packed.data() + blocks * 32 * stride, factors, tokens * sizeof(float));
        record = packed.data();
        factors = reinterpret_cast<const float*>(packed.data() + blocks * 32 * stride);
    }
    const record_view view{record, factors, s.h.stride};
    if (tables.bits == 8)
        return kernels::score_documents_1bit8(
            view, s.index.padded_dim, tables.luts, queries, nq, 0, tokens);
    return kernels::score_documents_1bit<1>(
        view, s.index.padded_dim, tables.luts, queries, nq, 0, tokens);
}

void flat_store::unpack_signs(size_t doc, const uint8_t* record, uint8_t* output) const {
    const auto& s = *state_;
    s.check(doc);
    const size_t tokens = s.index.doc_len(doc);
    if (!tokens)
        return;
    if (s.h.block)
        std::memcpy(output, record, tokens * s.h.stride);
    else
        kernels::unpack_packed_signs(record, s.h.stride, 0, tokens, output);
}

int flat_store::direct_fd() const {
    return state_->direct->view().first_fd();
}

const io::striped_file& flat_store::direct_file() const {
    return state_->direct->view();
}

std::vector<size_t> flat_store::page_mates(const std::vector<size_t>& docs) const {
    const auto& s = *state_;
    if (s.offsets.empty())
        throw std::logic_error("page_mates needs the disk flat layout");
    std::call_once(s.by_offset_once, [&] {
        for (size_t d = 0; d < s.h.docs; ++d)
            if (record_size(s.h, s.index.doc_len(d)))
                s.by_offset.push_back(uint32_t(d));
        std::sort(s.by_offset.begin(), s.by_offset.end(), [&](uint32_t a, uint32_t b) {
            return s.offsets[a] < s.offsets[b];
        });
    });
    // The pages read: the documents' record pages as merged intervals [first, last], as the reads
    // coalesce them at gap 0.
    std::vector<std::pair<uint64_t, uint64_t>> spans;
    spans.reserve(docs.size());
    for (size_t d : docs) {
        s.check(d);
        const size_t b = record_size(s.h, s.index.doc_len(d));
        if (!b)
            continue;
        spans.push_back({s.offsets[d] / page_bytes, (s.offsets[d] + b - 1) / page_bytes});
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
        auto it = std::lower_bound(s.by_offset.begin(),
                                   s.by_offset.end(),
                                   first * page_bytes,
                                   [&](uint32_t d, uint64_t off) { return s.offsets[d] < off; });
        for (; it != s.by_offset.end() && s.offsets[*it] < (last + 1) * page_bytes; ++it) {
            const size_t d = *it, b = record_size(s.h, s.index.doc_len(d));
            if ((s.offsets[d] + b - 1) / page_bytes > last)
                continue;
            if (!std::binary_search(asked.begin(), asked.end(), d))
                out.push_back(d);
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::vector<io::fetch_extent> flat_store::extents(const std::vector<size_t>& docs) const {
    const auto& s = *state_;
    std::vector<io::fetch_extent> out(docs.size());
    for (size_t i = 0; i < docs.size(); ++i) {
        s.check(docs[i]);
        const size_t bytes = record_size(s.h, s.index.doc_len(docs[i]));
        if (!bytes)
            continue;
        out[i] = io::aligned_extent(s.offsets[docs[i]], bytes, s.align);
    }
    return out;
}

void flat_store::prepare_refine(const query_object* queries,
                                size_t nq,
                                kernels::refine_tables& out) const {
    const auto& s = *state_;
    if (s.refine == kernels::refine_kernel::fastscan ||
        s.refine == kernels::refine_kernel::rabitq_lut)
        return kernels::prepare_lut_tables(queries,
                                           nq,
                                           s.index.padded_dim,
                                           s.refine_query_bits,
                                           out,
                                           s.refine == kernels::refine_kernel::rabitq_lut);
    out.bits = s.refine_query_bits;
    out.luts.clear();
    // VNNI: the AMX rows' quantization and layout, so the scores are the same.
    if (s.refine == kernels::refine_kernel::vnni) {
        out.amx = out.has_rows = false;
        out.vnni = true;
        kernels::residual_int::build_layout(
            queries, nq, s.index.padded_dim, 0, out.rows, s.refine_query_bits);
        return;
    }
    out.amx = true;
    out.vnni = false;
    kernels::fastscan_amx::prepare(queries, nq, s.index.padded_dim, out.tiles, s.refine_query_bits);
    out.has_rows = s.h.block != 0;
    if (out.has_rows)
        kernels::residual_int::build_layout(
            queries, nq, s.index.padded_dim, 0, out.rows, s.refine_query_bits);
}

flat_store::record_scorer flat_store::scorer(const kernels::refine_tables& tables,
                                             const query_object* queries,
                                             size_t nq) const {
    return [this, &tables, queries, nq](size_t doc, const uint8_t* record) {
        return score_record(doc, record, tables, queries, nq);
    };
}

flat_store::fetch_result flat_store::fetch_and_score(const exec::team& team,
                                                     const std::vector<size_t>& docs,
                                                     const kernels::refine_tables& tables,
                                                     const query_object* queries,
                                                     size_t nq,
                                                     bool overlap,
                                                     io::fetch_slot slot,
                                                     const scored_consumer* scored) const {
    const auto& s = *state_;
    const size_t n = docs.size();
    const auto items = extents(docs);
    fetch_result result;
    result.scores.resize(n);
    const auto score = scorer(tables, queries, nq);
    using clock = std::chrono::steady_clock;
    auto ms_since = [](clock::time_point t) {
        return std::chrono::duration<double, std::milli>(clock::now() - t).count();
    };
    if (!s.resident.empty()) {
        // In DRAM: no reads; records point into the loaded file.
        const auto started = clock::now();
        result.records.assign(n, nullptr);
        for (size_t i = 0; i < n; ++i)
            if (items[i].bytes)
                result.records[i] = s.resident.data() + s.offsets[docs[i]];
        const size_t ahead = s.refine_prefetch;
        team.for_each(
            n,
            [&](size_t i, size_t worker) {
                // Prefetch the record `ahead` candidates on into L2 and outer levels
                // (_MM_HINT_T1), one hint per 64-byte line.
                if (ahead && i + ahead < n && result.records[i + ahead]) {
                    const auto* p = reinterpret_cast<const char*>(result.records[i + ahead]);
                    const size_t bytes = record_size(s.h, s.index.doc_len(docs[i + ahead]));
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
    if (s.ivf) {
        // IVF source: gather each record into the slot's arena, then score it. Each record's
        // place is rounded up to 64 bytes.
        const auto started = clock::now();
        std::vector<size_t> at(n);
        size_t need = 0;
        for (size_t i = 0; i < n; ++i) {
            at[i] = need;
            const size_t bytes =
                items[i].bytes ? bytes_of(s.index.doc_len(docs[i]), s.h.stride) : 0;
            need += (bytes + 63) & ~size_t(63);
        }
        auto& arenas = team.shared<ivf_gather_arenas>().slots;
        if (size_t(slot) >= arenas.size())
            throw std::out_of_range("fetch slot");
        auto& arena = arenas[size_t(slot)];
        if (need > arena.size())
            arena = io::byte_buffer(need + need / 4);
        uint8_t* const base = arena.data();
        result.records.assign(n, nullptr);
        for (size_t i = 0; i < n; ++i)
            if (items[i].bytes)
                result.records[i] = base + at[i];
        std::vector<double> gathered(team.size(), 0.0);
        team.for_each(
            n,
            [&](size_t i, size_t worker) {
                if (!result.records[i]) {
                    result.scores[i] = score(docs[i], nullptr);
                    if (scored)
                        (*scored)(i, result.scores[i], nullptr, worker);
                    return;
                }
                const auto t = clock::now();
                s.gather(docs[i], base + at[i]);
                gathered[worker] += ms_since(t);
                result.scores[i] = score(docs[i], result.records[i]);
                if (scored)
                    (*scored)(i, result.scores[i], result.records[i], worker);
            },
            4);
        result.metrics.span_ms = ms_since(started);
        result.metrics.fetch_ms = *std::max_element(gathered.begin(), gathered.end());
        result.metrics.compute_ms = std::max(0.0, result.metrics.span_ms - result.metrics.fetch_ms);
        return result;
    }
    io::fetch_timing timing;
    fetch_batch(
        team,
        s.direct->view(),
        items,
        slot,
        s.fetch,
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
