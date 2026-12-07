#pragma once
// The persisted IVF: the IVF tier's leaves in one file, each a payload of one-bit
// codes and document IDs, behind a checksummed header and a leaf table (offset, token count,
// payload size, CRC per leaf). The resident backend loads it whole into DRAM; the partition
// backend reads it leaf by leaf from SSD. Leaves may be stored in any order, so a placement
// can put co-probed leaves next to each other (persisted_ivf_image). .agents/formats.md describes
// the file.
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "core/token_types.hpp"
#include "io/bulk_read.hpp"
#include "io/striped_file.hpp"

namespace mars::exec {
class team;
}

namespace mars::storage {
// What the persisted IVF needs from the in-memory index: sizes, the source arrays its identity
// fingerprint covers, and the rotation. Borrowed for the duration of ivf_fingerprint() or the
// persisted_ivf constructor only. A one_bit_index converts to this implicitly (search/one_bit_index.hpp),
// and shape_source gives a served index's shape alone.
struct ivf_source {
    size_t num_tokens = 0, dim = 0, padded_dim = 0, num_docs = 0, num_leaves = 0;
    std::span<const char> codes;     // one-bit codes, num_tokens x padded_dim / 8 bytes
    std::span<const float> factors;  // one per token
    std::span<const doc_offset_t> document_offsets;
    std::span<const doc_id_t> token_documents;
    bool has_ivf = false;  // inverted lists present
    std::span<const token_id_t> inverted_lists;
    std::span<const size_t> leaf_offsets;
    std::function<void(const float*, float*)> rotate;  // empty: no rotator
};
// One leaf's payload, the same in the file, in DRAM and in a read buffer: its one-bit codes,
// packed in 32-token FastScan batches (padded_tokens x code_stride bytes), then its document IDs
// (padded_tokens int32, ascending; padding entries -1). The file stores no per-token factors: the
// scan kernels score sign codes only. A borrowed view; the resident owner must outlive all views
// and complete load_payload() before readers start, and its payload never moves after that.
struct ivf_leaf_view {
    const uint8_t* data = nullptr;
    size_t tokens = 0, padded_tokens = 0, code_stride = 0;

    const uint8_t* codes() const { return data; }

    const doc_id_t* doc_ids() const {
        return data ? reinterpret_cast<const doc_id_t*>(data + padded_tokens * code_stride)
                    : nullptr;
    }
};

// One leaf's payload (ivf_leaf_view's layout), owned.
struct ivf_leaf_buffer {
    aligned_vector_64<uint8_t> bytes;
    size_t tokens = 0, padded_tokens = 0, code_stride = 0;

    ivf_leaf_view view() const {
        return {bytes.empty() ? nullptr : bytes.data(), tokens, padded_tokens, code_stride};
    }

    const uint8_t* codes() const { return bytes.data(); }

    const doc_id_t* doc_ids() const { return view().doc_ids(); }
};
// resident: the whole file in DRAM; partition: leaves read from SSD.
enum class ivf_backend {
    kResident,
    kPartition
};

// A persisted IVF's header fields. payload_bytes: the file's data region (leaves and the
// padding that page-aligns them).
struct ivf_file_info {
    uint64_t leaves = 0, tokens = 0, payload_bytes = 0, file_bytes = 0, index_identity = 0;
};

// The fingerprint of the codes, scales, mappings, inverted lists and rotation that a persisted
// IVF records as its identity, hashed on `team`; needs the full source.
uint64_t ivf_fingerprint(const ivf_source&, const exec::team& team);

// The leaves persisted_ivf_image stores: the index's sizes and identity (ivf_fingerprint), each
// leaf's token count, and its payload (ivf_payload_bytes bytes): a pointer into the source, or
// into `scratch` (thread-local to the caller). Called from OpenMP threads, once per leaf.
struct ivf_image_source {
    uint64_t num_tokens = 0, dim = 0, padded_dim = 0, num_docs = 0, num_leaves = 0, identity = 0;
    std::vector<uint64_t> tokens;  // per leaf
    std::function<const uint8_t*(size_t leaf, ivf_leaf_buffer& scratch)> payload;
};

// The IVF file of `source` with its leaves stored in `order` (file position -> leaf, a
// permutation), e.g. co-probed leaves adjacent so that their reads merge. A leaf moves to the
// next 4 KiB page boundary whenever that makes it touch fewer pages (a leaf of at most a page
// never crosses a page; a larger one starts on a page): SSD reads cost per page. The padding
// stays below a page, so co-probed neighbours still merge into one read. The buffer's size is a
// multiple of the page; mars_build writes it as the index's IVF tier.
io::byte_buffer persisted_ivf_image(const ivf_image_source& source,
                                    const std::vector<uint32_t>& order);
// A leaf payload's size from its token count.
uint64_t ivf_payload_bytes(uint64_t tokens, uint64_t code_stride);
// Checks a leaf buffer: its sizes, and document IDs in range and ascending.
void validate_ivf_leaf(const ivf_leaf_buffer& buffer,
                       uint64_t tokens,
                       uint64_t code_stride,
                       uint64_t docs);

class persisted_ivf {
public:
    // Opens and checks the file against the index (header, table, leaf extents), on `team`. `direct`:
    // the partition backend reads with O_DIRECT. `defer_payload`: activate later, with
    // load_payload(). expected_identity, when given, replaces recomputing the fingerprint from
    // the source's codes (which may be absent), e.g. one taken from a verified flat file.
    persisted_ivf(const std::string&,
                  const ivf_source&,
                  ivf_backend,
                  const exec::team& team,
                  bool direct = false,
                  bool defer_payload = false,
                  const uint64_t* expected_identity = nullptr);
    // Activates the backend: loads and checks the whole payload (resident) or opens the
    // partition reader. Lets the caller validate the identity first and release the source's
    // document arrays before the payload is loaded. Call before any query worker starts;
    // idempotent, not thread-safe. The reads and checks run on `team`.
    void load_payload(const exec::team& team);
    ~persisted_ivf();
    persisted_ivf(const persisted_ivf&) = delete;
    persisted_ivf& operator=(const persisted_ivf&) = delete;
    // Copies a resident leaf into `buffer`, checked (resident backend only).
    void read_leaf(size_t, ivf_leaf_buffer&) const;

    // A leaf's aligned read: offset and bytes in the file, and the payload's offset in it.
    struct read_extent {
        uint64_t offset;
        size_t bytes, payload_offset;
    };

    bool has_partition_reader() const;
    // The partition file's first descriptor, borrowed: keep this object until asynchronous reads
    // drain.
    int partition_fd() const;
    // The partition file for fetch_batch / fetch_job: one file, or its stripes over drives.
    const io::striped_file& partition_file() const;
    // A leaf's read, rounded out to `align` (a power of two, 512 .. 4096).
    read_extent leaf_extent(size_t, size_t align = 4096) const;
    // Reads leaf `cid` with pread into a destination that is 4 KiB aligned and covers the
    // whole read extent. Returns a checked view, valid while the caller keeps its buffer.
    ivf_leaf_view read_partition(size_t, unsigned char*, size_t capacity) const;
    // Reads a page-aligned range of the file (e.g. a coalesced union of leaf extents) into
    // the caller's buffer.
    void read_partition_extent(uint64_t offset,
                               size_t bytes,
                               unsigned char*,
                               size_t capacity) const;
    // The checked view of leaf `cid` inside `bytes` of data read from file offset `offset`.
    ivf_leaf_view partition_view(size_t cid,
                                 uint64_t offset,
                                 const unsigned char*,
                                 size_t bytes) const;
    bool has_resident_view() const;
    ivf_leaf_view resident_view(size_t) const;
    ivf_file_info info() const;
    size_t resident_payload_bytes() const;
    size_t leaf_tokens(size_t) const;

private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}  // namespace mars::storage
