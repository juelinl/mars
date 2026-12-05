#pragma once
// Where a build writes, and the two spills its raw pass streams to the drives: the 8-bit residual
// records in token order, and the k-means training sample. Both are striped over the shard roots
// like a tier, so the drives absorb what would otherwise not fit in DRAM; build_onepass removes
// them before it publishes the bundle.
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <vector>
#include "construction/hkm.hpp"
#include "io/bulk_read.hpp"
#include "io/striped_file.hpp"

namespace mars::construction {
// The bundle directory, the shard roots its tier files are striped over (none, or 2 to 255), and
// the stripe unit.
struct build_place {
    std::filesystem::path out;
    std::vector<std::string> roots;
    uint64_t stripe_unit = 0;
    size_t write_threads = 8;  // per striped write: max(8, 4 x roots)

    build_place(const std::string& out_dir, std::vector<std::string> shard_roots, uint64_t unit);
    // OUT/relative.
    std::string path(const std::string& relative) const;
    // relative's shard on each root (empty without roots).
    std::vector<std::string> shards(const std::string& relative) const;
    // Removes relative (its sidecar and shards too) and any spill directory left empty.
    void remove(const std::string& relative) const;
};

// The 8-bit residual records (padded dimension codes, then the float scale), spilled in token
// order during the raw pass. Each raw chunk's records are written in the background while the
// next chunk is encoded; the residual planes read them back by document (read).
class residual_spill {
public:
    static constexpr const char* relative = "spill/residual8.rec";

    // Records of `record_bytes`, written `chunk_rows` at a time (whole stripe units).
    residual_spill(const build_place& place, size_t record_bytes, size_t chunk_rows);
    // The buffer for the chunk starting at token `first`, once its previous write completed.
    uint8_t* buffer(size_t first);
    // Writes `count` records of the chunk at `first` from buffer(first) in the background.
    void write(size_t first, size_t count);
    // Waits for the writes and opens the file for reading.
    void finish();
    // `tokens` records from token `first_token` on (thread-safe after finish).
    void read(size_t first_token, size_t tokens, uint8_t* dst) const;
    size_t record_bytes() const { return record_bytes_; }

private:
    std::string path_;
    std::vector<std::string> shards_;
    size_t record_bytes_, chunk_rows_;
    std::unique_ptr<io::striped_writer> writer_;
    io::byte_buffer buffers_[2];
    std::future<void> pending_[2];
    std::unique_ptr<io::striped_handle> reader_;
};

// The k-means training sample, spilled during the raw pass and striped like a tier. One file holds
// the rows in sample order, written a buffer at a time in the background. A second holds the same
// blocks with their rows grouped by parent by a stable counting sort, so each parent's rows form
// one run per block. Only the coarse k-means' subset stays in memory. train_hkm reads the sample
// through sample() (an hkm_sample).
class sample_spill {
public:
    static constexpr const char* relative = "spill/sample.f32";
    static constexpr const char* sorted_relative = "spill/sample-by-parent.f32";
    static constexpr size_t kBlockRows = size_t(1) << 20;  // per scan block and per sorted block

    // Rows of `dim` floats; `expected` rows in all, of which the coarse k-means keeps `sub`.
    sample_spill(const build_place& place, size_t dim, size_t expected, size_t sub);
    // Appends `count` rows taken from rows[at[i]] (each dim floats), keeping the coarse subset.
    void append(const float* rows, const uint32_t* at, size_t count);
    // Flushes the last buffer and waits for the writes.
    void finish();
    size_t total() const { return total_; }
    // The sample as train_hkm reads it (valid while this object lives).
    hkm_sample sample();

private:
    size_t row_bytes() const { return dim_ * 4; }
    size_t buffer_rows() const { return buffers_[0].size() / row_bytes(); }
    size_t subset_index(size_t j) const;
    void flush();

    const build_place& place_;
    size_t dim_, total_ = 0, expected_, sub_;
    std::string path_, sorted_path_;
    std::vector<std::string> shards_, sorted_shards_;
    std::unique_ptr<io::striped_writer> writer_;
    io::byte_buffer buffers_[2];
    std::future<void> pending_[2];
    size_t slot_ = 0, fill_ = 0;
    uint64_t written_ = 0;
    std::vector<float> subset_;        // sub x dim
    std::vector<uint32_t> run_start_;  // per sorted block: parents + 1 row offsets in the block
    size_t parents_ = 0;
    std::unique_ptr<io::striped_handle> sorted_;
};
}  // namespace mars::construction
