#pragma once
// The persisted IVF: the IVF tier's buckets (clusters) in one file, each a payload of one-bit
// codes, per-token factors and document IDs, behind a checksummed header and a bucket table
// (offset, token count, CRC per bucket). The resident backend loads it whole into DRAM; the
// partition backend reads it bucket by bucket from SSD. Buckets may be stored in any order, so
// a placement can put co-probed buckets next to each other (relayout_persisted_ivf).
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "core/aligned_allocator.hpp"
#include "core/token_types.hpp"
#include "io/bulk_read.hpp"
#include "io/striped_file.hpp"

namespace mars::storage {
// What the persisted IVF needs from the in-memory index: sizes, the source arrays its identity
// fingerprint covers, and the rotation. Borrowed for the duration of build_persisted_ivf() or the
// persisted_ivf constructor only. mvr_index converts to this implicitly (search/index.hpp).
struct ivf_source {
    size_t n = 0, d = 0, padded_dim = 0, num_docs = 0, n_clusters = 0;
    const char* one_bit_code = nullptr;
    size_t one_bit_code_size = 0;
    const float* one_bit_factor = nullptr;
    size_t one_bit_factor_size = 0;
    const doc_offset_t* doc_ptrs = nullptr;
    size_t doc_ptrs_size = 0;
    const doc_id_t* doc_ids = nullptr;
    size_t doc_ids_size = 0;
    bool has_ivf = false;  // inverted lists present
    const token_id_t* inv_list = nullptr;
    size_t inv_list_size = 0;
    const size_t* cluster_pos = nullptr;
    size_t cluster_pos_size = 0;
    std::function<void(const float*, float*)> rotate;  // empty: no rotator
};
// How a cluster stores its per-token factors (1 / <o_bar, o>, the one-bit estimator's
// correction): fp32 as encoded, rounded to fp16, or none. With none, the one-bit stages use 1.
// For L2-normalized tokens quantized without a centroid residual the factor is 2 / |Po|_1, which
// is nearly constant, so dropping it rescales scores by about that constant. The residual
// reranking keeps its own fp32 scales.
enum class factor_format : uint8_t {
    fp32 = 0,
    fp16 = 1,
    none = 2
};

inline size_t factor_bytes(factor_format f) {
    return f == factor_format::fp32 ? 4 : f == factor_format::fp16 ? 2 : 0;
}

const char* factor_format_name(factor_format f);  // fp32 | fp16 | none
factor_format parse_factor_format(const std::string& name);

// A borrowed view of one cluster's immutable payload. The resident owner must outlive all views
// and complete load_payload() before readers start; its payload never moves after that. A
// payload is [padded_tokens x code_stride codes][padded_tokens factors, as `factors_stored`]
// [IDs: padded_tokens int32, or delta-coded]. Resident views always hold fp32 factors and int32
// IDs.
struct ivf_cluster_view {
    const uint8_t* data = nullptr;
    size_t tokens = 0, padded_tokens = 0, code_stride = 0;
    factor_format factors_stored = factor_format::fp32;
    // Optional separate metadata arrays for immutable resident SoA storage.
    const float* separate_factors = nullptr;
    const doc_id_t* separate_doc_ids = nullptr;
    // Delta-coded document IDs (file v4 or v5, read from SSD): doc_ids() is null until a reader
    // decodes them (decode_delta_ids) and points separate_doc_ids at the result.
    const uint8_t* delta_ids = nullptr;
    size_t delta_bytes = 0;

    bool has_delta_ids() const { return delta_ids && !separate_doc_ids; }

    const uint8_t* codes() const { return data; }

    // fp32 factors: stored, or set by a reader (expand_factors); null while they are stored as
    // fp16 or not at all.
    const float* factors() const {
        return separate_factors ? separate_factors
               : data && factors_stored == factor_format::fp32
                   ? reinterpret_cast<const float*>(data + padded_tokens * code_stride)
                   : nullptr;
    }

    const uint16_t* half_factors() const {  // fp16 storage
        return data && factors_stored == factor_format::fp16
                   ? reinterpret_cast<const uint16_t*>(data + padded_tokens * code_stride)
                   : nullptr;
    }

    const doc_id_t* doc_ids() const {
        return separate_doc_ids ? separate_doc_ids
               : delta_ids      ? nullptr
               : data           ? reinterpret_cast<const doc_id_t*>(
                            data + padded_tokens * (code_stride + factor_bytes(factors_stored)))
                      : nullptr;
    }

    // Bytes of the stored payload (codes, factors, IDs as stored).
    size_t payload_bytes() const {
        if (!data)
            return 0;
        if (delta_ids)
            return size_t(delta_ids - data) + delta_bytes;
        return padded_tokens * (code_stride + factor_bytes(factors_stored) + sizeof(int));
    }
};

// A view's fp32 factors for the scan kernels: fp32 as stored; fp16 converted into `scratch`; none:
// `ones`, grown to padded_tokens and never shrunk (padding lanes need no zeros, since the
// kernels mask by token count). Points view.separate_factors at them unless stored as fp32.
void expand_factors(ivf_cluster_view& view, std::vector<float>& scratch, std::vector<float>& ones);
// Delta-coded IDs, per 32-entry tile of a cluster: the tile's first ID (int32), the bit width w of
// its largest gap (uint8), then the tile's gaps (each ID minus the previous one; IDs ascend) as
// w-bit fields, least significant bit first, rounded up to a byte. Decodes the view's IDs into
// `out` (padded_tokens entries; padding is -1). Throws on malformed input.
void decode_delta_ids(const ivf_cluster_view& view, std::vector<doc_id_t>& out);

// One cluster's payload in the v3 layout (codes, fp32 factors, int32 IDs), owned.
struct ivf_cluster_buffer {
    aligned_vector_64<uint8_t> bytes;
    size_t tokens = 0, padded_tokens = 0, code_stride = 0;

    ivf_cluster_view view() const {
        return {bytes.empty() ? nullptr : bytes.data(), tokens, padded_tokens, code_stride};
    }

    const uint8_t* codes() const { return bytes.data(); }

    const float* factors() const {
        return bytes.empty()
                   ? nullptr
                   : reinterpret_cast<const float*>(bytes.data() + padded_tokens * code_stride);
    }

    const doc_id_t* doc_ids() const {
        return bytes.empty() ? nullptr
                             : reinterpret_cast<const doc_id_t*>(
                                   bytes.data() + padded_tokens * (code_stride + sizeof(float)));
    }
};
// resident: the whole file in DRAM; partition: buckets read from SSD.
enum class ivf_backend {
    resident,
    partition
};

// A persisted IVF's header fields.
struct ivf_file_info {
    uint64_t clusters = 0, tokens = 0, payload_bytes = 0, file_bytes = 0, index_identity = 0;
    factor_format factors = factor_format::fp32;  // as stored (resident views always hold fp32)
    bool delta_ids = false;
    uint64_t version = 3;
};

// The fingerprint of the codes, scales, mappings, inverted lists and rotation that a persisted
// IVF records as its identity; needs the full source.
uint64_t ivf_fingerprint(const ivf_source&);
// Writes a v3 file at the path (refuses to overwrite). The producer fills each cluster's codes,
// factors and IDs in one aligned buffer, structure of arrays; the builder validates sizes, IDs
// (valid and sorted) and factors (finite), then checksums the payload. Returns the recorded
// identity (the fingerprint). With parallel_produce the producer is called from OpenMP threads
// and must be thread-safe; the file is the same either way.
uint64_t build_persisted_ivf(const std::string&,
                             const ivf_source&,
                             const std::function<void(size_t, ivf_cluster_buffer&)>&,
                             bool parallel_produce = false);
// Rewrites a persisted IVF with its clusters stored in `order` (file position -> cluster id, a
// permutation), e.g. co-probed clusters adjacent so that their reads merge. With the default
// options, cluster ids, payloads, checksums and identity are unchanged and only the offset table
// moves. Every cluster's checksum is verified as it is read from the source.
//
// page_aligned: a cluster moves to the next 4 KiB page boundary whenever that makes it touch
// fewer pages (a cluster of at most a page never crosses a page; a larger one starts on a page),
// as the flat tier's aligned placement does for records. SSD reads cost per 4 KiB page, and
// packed clusters lose pages to rounding. The padding stays below a page, so co-probed
// neighbours still merge into one read.
//
// delta_ids: store the document IDs delta-coded per 32-entry tile (file v4; decode_delta_ids),
// which shrinks the IDs and so the pages a query reads. Codes and factors are unchanged; each
// cluster's payload is rounded up to 64 bytes and its size kept in the cluster table. Loading
// such a file resident expands the IDs, so resident views are unchanged; partition (SSD) views
// carry delta_ids.
//
// factors: how the output stores factors (file v5 when not fp32: a 128-byte header naming the
// factor and ID formats; fp16 rounds to nearest, none drops them). The source must store fp32
// factors or the same format.
void relayout_persisted_ivf(const std::string& source,
                            const std::string& output,
                            const std::vector<uint32_t>& order,
                            bool page_aligned = false,
                            bool delta_ids = false,
                            factor_format factors = factor_format::fp32);

// The clusters relayout_persisted_ivf_image places: the source file's header fields it keeps, the
// payload format, and each cluster's payload (a v3 payload of codes, fp32 factors and int32 IDs
// when factors is fp32 and delta is false).
struct ivf_relayout_source {
    uint64_t n = 0, d = 0, padded = 0, docs = 0, clusters = 0, identity = 0;
    factor_format factors = factor_format::fp32;
    bool delta = false;
    std::vector<uint64_t> tokens, payload_bytes;  // per cluster
    // Cluster c's payload of payload_bytes[c] bytes: a pointer into the source, or into
    // `scratch` (thread-local to the caller). Called from OpenMP threads, once per cluster, and
    // once more to size delta-coded IDs.
    std::function<const uint8_t*(size_t c, ivf_cluster_buffer& scratch)> payload;
};

// The whole file relayout_persisted_ivf writes (same arguments), from a source in memory, e.g.
// clusters packed straight from an index (packed_ivf_source in construction/packed_ivf.hpp): byte
// for byte the relayout of the file build_persisted_ivf writes for that index. The buffer's size
// is a multiple of the page.
io::byte_buffer relayout_persisted_ivf_image(const ivf_relayout_source& source,
                                             const std::vector<uint32_t>& order,
                                             bool page_aligned = false,
                                             bool delta_ids = false,
                                             factor_format factors = factor_format::fp32);
// A v3 cluster payload's size from its token count.
uint64_t ivf_payload_bytes(uint64_t tokens, uint64_t code_stride);
// Checks a v3 cluster buffer as build_persisted_ivf does (sizes, finite factors, IDs valid and
// sorted).
void validate_ivf_cluster(const ivf_cluster_buffer& buffer,
                          uint64_t tokens,
                          uint64_t code_stride,
                          uint64_t docs);

class persisted_ivf {
public:
    // Opens and checks the file against the index (header, table, cluster extents). `direct`:
    // the partition backend reads with O_DIRECT. `defer_payload`: activate later, with
    // load_payload(). expected_identity, when given, replaces recomputing the fingerprint from
    // the source's codes (which may be absent), e.g. one taken from a verified flat file.
    persisted_ivf(const std::string&,
                  const ivf_source&,
                  ivf_backend,
                  bool direct = false,
                  bool defer_payload = false,
                  const uint64_t* expected_identity = nullptr);
    // Activates the backend: loads and checks the whole payload (resident) or opens the
    // partition reader. Lets the caller validate the identity first and release the source's
    // document arrays before the payload is loaded. Call before any query worker starts;
    // idempotent, not thread-safe.
    void load_payload();
    ~persisted_ivf();
    persisted_ivf(const persisted_ivf&) = delete;
    persisted_ivf& operator=(const persisted_ivf&) = delete;
    // Copies a resident cluster into `buffer`, checked (resident backend only).
    void read_cluster(size_t, ivf_cluster_buffer&) const;

    // A cluster's aligned read: offset and bytes in the file, and the payload's offset in it.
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
    // A cluster's read, rounded out to `align` (a power of two, 512 .. 4096).
    read_extent cluster_extent(size_t, size_t align = 4096) const;
    // Reads cluster `cid` with pread into a destination that is 4 KiB aligned and covers the
    // whole read extent. Returns a checked view, valid while the caller keeps its buffer.
    ivf_cluster_view read_partition(size_t, unsigned char*, size_t capacity) const;
    // Reads a page-aligned range of the file (e.g. a coalesced union of cluster extents) into
    // the caller's buffer.
    void read_partition_extent(uint64_t offset,
                               size_t bytes,
                               unsigned char*,
                               size_t capacity) const;
    // The checked view of cluster `cid` inside `bytes` of data read from file offset `offset`.
    ivf_cluster_view partition_view(size_t cid,
                                    uint64_t offset,
                                    const unsigned char*,
                                    size_t bytes) const;
    bool has_resident_view() const;
    ivf_cluster_view resident_view(size_t) const;
    ivf_file_info info() const;
    size_t resident_payload_bytes() const;
    size_t cluster_tokens(size_t) const;
    // A process-unique id of this object, which tells loaders whether the file changed.
    uint64_t instance_id() const;

private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}  // namespace mars::storage
