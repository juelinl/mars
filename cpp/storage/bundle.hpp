#pragma once
// Index bundle: one directory holding a complete, consistent serving index. manifest.json names
// every file with its kind, precision (bits), layout and size, and, for each tier, its layouts
// and the one served by default; a reader may choose another layout per tier.
//
//   BUNDLE/
//     manifest.json
//     rotation.bin                        the rotation (and the index dimensions)
//     documents.bin                       document lengths (doclens format)
//     router/leaves.sq8.bin               int8 IVF router (tier router_leaves)
//     base/ivf/1bit.<layout>.bin          persisted IVF leaves (tier ivf)
//     base/flat/1bit.<layout>.bin         1-bit document records (tier flat)
//     base/residual/8bit-{hi,lo}.<layout>.bin
//                                         the 8-bit residual's high and low 4-bit planes, read by
//                                         progressive reranking (tiers residual_hi, residual_lo)
//     orders/doc.<name>.u32               document placement orders (kind doc_order; no tier)
//     orders/ivf.<name>.u32               IVF leaf orders (kind ivf_order; no tier)
//
// The orders let a bundle be rebuilt byte for byte (mars_build's doc_order and ivf_order); search
// ignores them. mars_build stores the two orders it laid the bundle out in, named
// identity (an identity permutation), chain (computed: the document kNN chain and the IVF leaf
// chain), or after the file it was given (KIND.NAME.u32 gives NAME, any other file its name
// without .u32).
//
// A tier file may be striped over drives: PATH.stripes then names its shards
// (io/striped_file.hpp). Opening checks that every listed file exists with the manifest's size
// and starts with its kind's magic; verify_bundle also recomputes the CRC32C hashes.
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>
#include "core/json.hpp"

namespace mars::storage {
struct bundle_file {
    std::string path, kind, layout, bits, hash;  // path relative to the bundle
    uint64_t bytes = 0;
};

class bundle {
public:
    // The manifest format this code reads and writes; other formats are refused.
    static constexpr const char* format = "chimera-bundle/3";
    // Parses the manifest and checks the files (existence, size, magic). `layouts`
    // (tier -> layout) overrides the served layouts; naming a missing tier or layout throws.
    explicit bundle(const std::string& dir, std::map<std::string, std::string> layouts = {});

    const std::string& dir() const { return dir_; }

    const std::string& id() const { return id_; }

    uint64_t documents() const { return documents_; }

    uint64_t tokens() const { return tokens_; }

    uint64_t partitions() const { return partitions_; }

    uint64_t dim() const { return dim_; }

    const std::vector<bundle_file>& files() const { return files_; }

    // Tiers: router_leaves, ivf, flat, residual_hi, residual_lo.
    // tier_file is the path of the tier's served file (the `layouts` override, else
    // the manifest's "serve"), tier_layout that layout's name; both are empty if the bundle has
    // no such tier.
    std::string tier_file(const std::string& tier) const;
    std::string tier_layout(const std::string& tier) const;
    // The path of a file given relative to the bundle.
    std::string file(const std::string& relative) const;

private:
    std::string dir_, id_;
    uint64_t documents_ = 0, tokens_ = 0, partitions_ = 0, dim_ = 0;
    std::vector<bundle_file> files_;

    struct tier {
        std::string serve;
        std::map<std::string, std::string> layouts;
    };

    std::map<std::string, tier> tiers_;
    std::map<std::string, std::string> overrides_;
};

// The index dimensions a manifest records.
struct bundle_shape {
    uint64_t dim = 0, padded_dim = 0, tokens = 0, documents = 0, partitions = 0;
};

// One file of a bundle being written.
struct bundle_entry {
    std::string path, kind, bits,
        layout;  // path relative to the bundle; layout: of the file's contents
    std::string tier,
        tier_layout;     // tier this file is a layout of (tier_layout defaults to layout)
    bool serve = false;  // served layout of its tier (default: the tier's first)
};

// Assembles a bundle in `dir`: tier files are written (or placed) there and recorded. publish()
// writes manifest.json last, after checking it, so a directory is never a bundle before every
// file is complete.
class bundle_writer {
public:
    explicit bundle_writer(
        std::string dir);  // creates dir; refuses one that already has a manifest

    const std::string& dir() const { return dir_; }

    std::string file(const std::string& relative) const;
    void add(bundle_entry entry);  // a file already at dir/entry.path
    // A file written elsewhere into dir/entry.path, or striped (dir/entry.path.stripes), whose
    // logical size and CRC32C are known: the manifest records them instead of reading it back.
    void add_known(bundle_entry entry, uint64_t bytes, uint32_t crc32c);
    // Places `source` at dir/entry.path (hard link, else copy) and adds it.
    void place(const std::string& source, bundle_entry entry, bool link = true);

    void record_hashes(bool on) { hash_ = on; }  // CRC32C of every file in the manifest

    // `build`: a JSON object recorded as the manifest's "build" (provenance, configuration,
    // timings). Throws, leaving no manifest, if the result does not open as a bundle.
    void publish(const bundle_shape& shape, const std::string& build);

private:
    std::string dir_;
    std::vector<bundle_entry> entries_;
    std::map<std::string, std::pair<uint64_t, uint32_t>> known_;  // path -> (bytes, crc32c)
    bool hash_ = false;
};

// Placement orders (see the layout above). `what`: doc or ivf. A name holds letters, digits, -, _
// and + only. order_path gives orders/<what>.<name>.u32, order_kind doc_order or ivf_order.
std::string order_path(const std::string& what, const std::string& name);
std::string order_kind(const std::string& what);
// The name under which a bundle stores an order it is laid out in: identity for an identity
// permutation; for an order read from the file `given`, NAME from a file named what.NAME.u32
// (e.g. another bundle's orders/doc.chain.u32), else the file's name without .u32 (characters a
// name may not hold become -); `computed` for an order computed by the builder (no file).
std::string order_name(const std::vector<uint32_t>& order,
                       const std::string& what,
                       const std::string& given,
                       const std::string& computed);
// Throws unless `order` is a permutation of 0 .. n - 1 (uint32: file position -> id).
void check_order(const std::vector<uint32_t>& order, size_t n, const std::string& what);
// Recomputes sizes and CRC32C hashes; throws on the first mismatch.
void verify_bundle(const std::string& dir, bool require_hashes);
// The CRC32C of a file's contents (standard initial value and final inversion); a striped file
// (PATH.stripes) is read through its stripes.
uint32_t crc32c_file(const std::string& path);
// The CRC32C of `bytes` in memory, equal to crc32c_file of a file holding them: 64 MiB chunks on
// `threads` OpenMP threads (0: all), combined with crc32c_combine.
uint32_t crc32c_bytes(const uint8_t* data, size_t bytes, int threads = 0);
// The CRC32C of A followed by B from crc(A), crc(B) and B's length.
uint32_t crc32c_combine(uint32_t crc_a, uint32_t crc_b, uint64_t bytes_b);
std::string utc_timestamp();  // now, as YYYY-MM-DDTHH:MM:SSZ
}  // namespace mars::storage
