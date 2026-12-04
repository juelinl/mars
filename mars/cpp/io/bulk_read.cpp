#include "io/bulk_read.hpp"
#include <fcntl.h>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <exception>
#include <mutex>
#include <new>
#include <stdexcept>
#include <system_error>
#include "io/striped_file.hpp"

namespace mars::io {
namespace {
constexpr size_t page = 4096, chunk = size_t(64) << 20, huge = size_t(2) << 20,
                 huge_min = size_t(64) << 20;
bool use_huge_pages = false;

void read_range(int fd, uint8_t* dst, size_t bytes, uint64_t offset) {
    while (bytes) {
        const auto n = pread(fd, dst, bytes, off_t(offset));
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::system_error(n < 0 ? errno : EIO, std::generic_category(), "bulk read");
        dst += n;
        bytes -= size_t(n);
        offset += uint64_t(n);
    }
}
}  // namespace

void set_huge_pages(bool on) {
    use_huge_pages = on;
}

bool huge_pages() {
    return use_huge_pages;
}

byte_buffer::byte_buffer(size_t bytes) : size_(bytes) {
    if (!bytes)
        return;
    const size_t align = use_huge_pages && bytes >= huge_min ? huge : page,
                 rounded = (bytes + align - 1) / align * align;
    void* p = nullptr;
    if (posix_memalign(&p, align, rounded))
        throw std::bad_alloc();
    if (align == huge)
        madvise(p, rounded, MADV_HUGEPAGE);  // advisory: falls back to 4 KiB pages
    data_.reset(static_cast<uint8_t*>(p));
}

void bulk_read(const std::string& path, uint64_t offset, uint8_t* dst, size_t bytes, int threads) {
    if (!bytes)
        return;
    // PATH, or the shards its .stripes sidecar names (io/striped_file.hpp): buffered descriptors,
    // and O_DIRECT ones where the file system allows them.
    const striped_handle buffered(path, O_RDONLY);
    striped_handle direct;
#ifdef O_DIRECT
    try {
        direct = striped_handle(path, O_RDONLY | O_DIRECT);  // optional; buffered fallback
    } catch (const std::system_error&) {
    }
#endif
    const striped_file& file = buffered.view();
    const striped_file* aligned_file = direct.is_open() ? &direct.view() : nullptr;
    // Chunks [offset + i * chunk, ...) on all readers at once. Each piece of a chunk (one stripe
    // unit of a striped file) reads its whole pages with O_DIRECT when its shard offset and its
    // destination are page aligned, which holds for all but the tail when offset and dst are.
    const size_t count = (bytes + chunk - 1) / chunk;
    std::exception_ptr error;
    std::mutex error_mutex;
#pragma omp parallel for schedule(dynamic, 1) \
    num_threads(threads > 0 ? threads : omp_get_max_threads())
    for (size_t i = 0; i < count; ++i) {
        try {
            const size_t begin = i * chunk, length = std::min(chunk, bytes - begin);
            file.for_each_piece(
                offset + begin, length, [&](int fd, uint64_t at, size_t n, size_t into) {
                    uint8_t* to = dst + begin + into;
                    const size_t aligned = aligned_file && at % page == 0 &&
                                                   reinterpret_cast<uintptr_t>(to) % page == 0
                                               ? n / page * page
                                               : 0;
                    if (aligned) {
                        const size_t shard = size_t(
                            std::find(file.fds.begin(), file.fds.end(), fd) - file.fds.begin());
                        read_range(aligned_file->fds[shard], to, aligned, at);
                    }
                    if (aligned < n)
                        read_range(fd, to + aligned, n - aligned, at + aligned);
                });
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error)
                error = std::current_exception();
        }
    }
    if (error)
        std::rethrow_exception(error);
}
}  // namespace mars::io
