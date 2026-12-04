#pragma once
// A tier file stored as one file or striped over several drives (MARS's own RAID 0, used instead
// of md). With n shards and stripe unit S, logical byte b lies in unit u = b / S, which by default
// is placed round robin (classic RAID 0): in shard u mod n at offset (u / n) S + b mod S. With a
// unit map, unit u lies in shard map[u] instead, after the units mapped to that shard before it:
// at offset (number of units v < u with map[v] = map[u]) S + b mod S. Any other assignment of
// units to drives is just another map.
// A striped file is described by a text sidecar PATH.stripes:
//   stripe <S bytes>
//   map <map file>   optional: one byte per unit, its shard (absolute, or relative to PATH's
//                    directory)
//   <shard path>     one line per shard, in stripe order (absolute, or relative to PATH's
//                    directory)
// Without a sidecar, PATH is opened as one file and reads are unchanged.
// striped_file is a non-owning view, which the fetch paths take (an int fd converts to a
// one-file view); striped_handle owns the descriptors.
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace mars::io {
struct striped_file {
    std::vector<int> fds;
    uint64_t stripe = 0;  // 0: one file (fds[0])
    // Unit map (nullptr: round robin): unit u's shard and its unit index within that shard, for
    // u < units; units beyond the map are placed round robin.
    const uint8_t* unit_shard = nullptr;
    const uint32_t* unit_local = nullptr;
    size_t units = 0;
    striped_file() = default;

    striped_file(int fd) : fds{fd} {}  // NOLINT: an fd is a one-file view

    striped_file(std::vector<int> shards, uint64_t stripe_bytes)
        : fds(std::move(shards)), stripe(stripe_bytes) {}

    bool striped() const { return stripe && fds.size() > 1; }

    int first_fd() const { return fds.empty() ? -1 : fds[0]; }

    size_t shards() const { return fds.size(); }

    // Calls f(fd, offset in that shard, bytes, offset within the logical range) for every piece
    // of [start, start + bytes), in order. A piece is the part within one stripe unit; a one-file
    // view has one piece.
    template <class F>
    void for_each_piece(uint64_t start, size_t bytes, F&& f) const {
        if (!striped()) {
            f(first_fd(), start, bytes, size_t(0));
            return;
        }
        const uint64_t n = fds.size();
        for (size_t done = 0; done < bytes;) {
            const uint64_t b = start + done, unit = b / stripe, in = b % stripe;
            const size_t len = size_t(std::min<uint64_t>(bytes - done, stripe - in));
            if (unit_shard && unit < units)
                f(fds[unit_shard[unit]], uint64_t(unit_local[unit]) * stripe + in, len, done);
            else
                f(fds[size_t(unit % n)], (unit / n) * stripe + in, len, done);
            done += len;
        }
    }

    // How many pieces [start, start + bytes) has.
    size_t pieces(uint64_t start, size_t bytes) const {
        if (!striped() || !bytes)
            return 1;
        return size_t((start + bytes - 1) / stripe - start / stripe + 1);
    }

    // Which shard holds logical byte b.
    size_t shard_of(uint64_t b) const {
        if (!striped())
            return 0;
        const uint64_t unit = b / stripe;
        return unit_shard && unit < units ? unit_shard[unit] : size_t(unit % fds.size());
    }
};

// Owns the descriptors of a tier file: PATH, or the shards its PATH.stripes sidecar lists, all
// opened with `flags`. Throws std::system_error or std::runtime_error when a file cannot be opened
// or the sidecar is malformed.
class striped_handle {
public:
    striped_handle() = default;
    striped_handle(const std::string& path, int flags);
    ~striped_handle();
    striped_handle(const striped_handle&) = delete;
    striped_handle& operator=(const striped_handle&) = delete;
    striped_handle(striped_handle&&) noexcept;
    striped_handle& operator=(striped_handle&&) noexcept;

    const striped_file& view() const { return view_; }

    bool is_open() const { return !view_.fds.empty(); }

    // The logical size (the shards' sizes summed; one file's size).
    uint64_t size() const { return size_; }

private:
    void close_all();
    striped_file view_;
    uint64_t size_ = 0;
    std::vector<uint8_t> shard_;   // unit map (empty: round robin)
    std::vector<uint32_t> local_;  // each unit's index within its shard
};

// Whether PATH has a stripes sidecar.
bool has_stripes(const std::string& path);
// Reads [offset, offset + bytes) of `file` with blocking pread(2), piece by piece.
void pread_striped(const striped_file& file, void* dst, size_t bytes, uint64_t offset);
// Writes `bytes` of `data` (4 KiB aligned) as the tier file PATH. With shard paths, the data is
// striped round robin in units of `unit` bytes over them (each is created; none may exist), and
// the sidecar PATH.stripes names them by absolute path; without, PATH is one file. The writes are
// large O_DIRECT writes (pwritev of `batch` consecutive units of a shard) on `threads` threads
// (0: 4 per shard, at most one per CPU), interleaved over the shards so that every drive is busy.
// A tail that is not a multiple of 4 KiB is written buffered. Returns wall seconds.
double write_striped(const std::string& path,
                     const uint8_t* data,
                     uint64_t bytes,
                     const std::vector<std::string>& shards,
                     uint64_t unit,
                     size_t threads = 0,
                     size_t batch = 16);

// write_striped in pieces, for a tier file laid out window by window. write(offset, data,
// bytes) takes an `offset` that is a multiple of piece() and a `bytes` that is a multiple of it
// except at the file's end. Ranges may be written in any order, and concurrently when they do
// not overlap. finish() syncs, closes and writes the sidecar, and returns wall seconds since
// construction.
class striped_writer {
public:
    striped_writer(const std::string& path,
                   const std::vector<std::string>& shards,
                   uint64_t unit,
                   size_t threads = 0,
                   size_t batch = 16);
    ~striped_writer();
    striped_writer(const striped_writer&) = delete;
    striped_writer& operator=(const striped_writer&) = delete;
    void write(uint64_t offset, const uint8_t* data, uint64_t bytes);
    double finish();

    // The offset granularity of write(): the unit, or 8 MiB for one file.
    uint64_t piece() const { return piece_; }

private:
    void close_all();
    std::string path_;
    std::vector<std::string> files_;
    bool striped_;
    uint64_t unit_ = 0, piece_ = 0;
    size_t threads_, batch_;
    std::vector<int> direct_, buffered_;
    std::chrono::steady_clock::time_point started_;
};

// The path of a bundle file's shard under one shard root:
// SHARD_ROOT/<bundle directory name>/<relative path>.
std::string shard_path(const std::string& shard_root,
                       const std::string& bundle_dir,
                       const std::string& relative);
}  // namespace mars::io
