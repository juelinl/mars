#include "storage/ivf_lookup.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <system_error>
#include "core/block_hash.hpp"
#include "io/bulk_read.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::storage {
namespace {
constexpr uint64_t page = 4096;
constexpr char magic[8] = {'C', 'H', 'I', 'V', 'F', 'L', 'K', '1'};

// Page 0 of the file; native little-endian fields.
struct header {
    char magic[8];
    uint64_t version = 1, tokens = 0, buckets = 0, padded = 0, ivf_identity = 0, positions_hash = 0;
};

static_assert(sizeof(header) <= page);

struct fd_guard {
    int fd;

    ~fd_guard() {
        if (fd >= 0)
            close(fd);
    }
};

void write_all(int fd, const void* data, size_t bytes, uint64_t offset) {
    auto* p = static_cast<const char*>(data);
    while (bytes) {
        const auto n = pwrite(fd, p, bytes, off_t(offset));
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::runtime_error("IVF lookup write failed");
        p += n;
        bytes -= size_t(n);
        offset += uint64_t(n);
    }
}
}  // namespace

std::vector<uint64_t> ivf_bucket_starts(const persisted_ivf& ivf) {
    const size_t buckets = ivf.info().clusters;
    std::vector<uint64_t> starts(buckets + 1, 0);
    for (size_t c = 0; c < buckets; ++c)
        starts[c + 1] = starts[c] + (ivf.cluster_tokens(c) + 31) / 32 * 32;
    if (starts.back() > std::numeric_limits<uint32_t>::max())
        throw std::overflow_error(
            "IVF padded positions exceed uint32 (the lookup index stores 32-bit positions)");
    return starts;
}

void write_ivf_lookup(const std::string& path,
                      uint64_t ivf_identity,
                      uint64_t buckets,
                      uint64_t padded,
                      const std::vector<uint32_t>& positions) {
    if (std::filesystem::exists(path) || std::filesystem::exists(path + ".partial"))
        throw std::runtime_error("refusing to overwrite IVF lookup " + path);
    for (uint32_t p : positions)
        if (p >= padded)
            throw std::invalid_argument("IVF lookup position outside the buckets");
    header h;
    std::memcpy(h.magic, magic, 8);
    h.tokens = positions.size();
    h.buckets = buckets;
    h.padded = padded;
    h.ivf_identity = ivf_identity;
    h.positions_hash = block_hash(positions.data(), positions.size() * sizeof(uint32_t));
    const std::string partial = path + ".partial";
    {
        fd_guard out{open(partial.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644)};
        if (out.fd < 0)
            throw std::system_error(errno, std::generic_category(), partial);
        std::vector<char> first(page, 0);
        std::memcpy(first.data(), &h, sizeof(h));
        write_all(out.fd, first.data(), first.size(), 0);
        write_all(out.fd, positions.data(), positions.size() * sizeof(uint32_t), page);
        if (fsync(out.fd))
            throw std::system_error(errno, std::generic_category(), "fsync IVF lookup");
    }
    std::filesystem::rename(partial, path);
}

ivf_lookup::ivf_lookup(const std::string& path, const persisted_ivf& ivf) {
    header h;
    {
        fd_guard in{open(path.c_str(), O_RDONLY | O_CLOEXEC)};
        if (in.fd < 0)
            throw std::system_error(errno, std::generic_category(), path);
        if (pread(in.fd, &h, sizeof(h), 0) != ssize_t(sizeof(h)) ||
            std::memcmp(h.magic, magic, 8) || h.version != 1)
            throw std::runtime_error("expected an IVF lookup file (v1): " + path);

        struct stat st {};

        if (fstat(in.fd, &st) || uint64_t(st.st_size) != page + h.tokens * sizeof(uint32_t))
            throw std::runtime_error("IVF lookup file length mismatch: " + path);
    }
    const auto info = ivf.info();
    if (h.ivf_identity != info.index_identity)
        throw std::runtime_error("IVF lookup was built for another IVF (fingerprint mismatch): " +
                                 path);
    starts_ = ivf_bucket_starts(ivf);
    if (h.buckets != info.clusters || h.padded != starts_.back() || h.tokens > info.tokens)
        throw std::runtime_error("IVF lookup/IVF shape mismatch: " + path);
    identity_ = h.ivf_identity;
    positions_.resize(h.tokens);
    io::bulk_read(path,
                  page,
                  reinterpret_cast<uint8_t*>(positions_.data()),
                  positions_.size() * sizeof(uint32_t));
    if (block_hash(positions_.data(), positions_.size() * sizeof(uint32_t)) != h.positions_hash)
        throw std::runtime_error("IVF lookup checksum mismatch: " + path);
    const size_t buckets = h.buckets, blocks = h.padded / 32;
    bucket_of_block_.resize(blocks);
#pragma omp parallel for schedule(dynamic, 4096)
    for (size_t c = 0; c < buckets; ++c)
        for (uint64_t b = starts_[c] / 32; b < starts_[c + 1] / 32; ++b)
            bucket_of_block_[b] = uint32_t(c);
    // Every position on a valid lane of its bucket, and no position twice (a bitmap of the seen
    // positions).
    std::vector<uint32_t> valid(buckets);
    for (size_t c = 0; c < buckets; ++c)
        valid[c] = uint32_t(ivf.cluster_tokens(c));
    std::vector<std::atomic<uint64_t>> seen((h.padded + 63) / 64);
    std::atomic<bool> bad{false};
    const size_t n = positions_.size();
#pragma omp parallel for schedule(static)
    for (size_t g = 0; g < n; ++g) {
        const uint32_t p = positions_[g];
        if (p >= h.padded) {
            bad.store(true, std::memory_order_relaxed);
            continue;
        }
        const uint32_t c = bucket_of_block_[p >> 5];
        const uint64_t bit = uint64_t(1) << (p % 64);
        if (p - starts_[c] >= valid[c] ||
            (seen[p / 64].fetch_or(bit, std::memory_order_relaxed) & bit))
            bad.store(true, std::memory_order_relaxed);
    }
    if (bad)
        throw std::runtime_error("IVF lookup positions are invalid or not distinct: " + path);
}

size_t ivf_lookup::memory_bytes() const {
    return positions_.size() * sizeof(uint32_t) + bucket_of_block_.size() * sizeof(uint32_t) +
           starts_.size() * sizeof(uint64_t);
}
}  // namespace mars::storage
