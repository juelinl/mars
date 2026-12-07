#include "mars/passages.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <climits>
#include <cstring>
#include <limits>
#include <mutex>
#include <string_view>
#include <system_error>
#include <utility>
#include "api/guard.hpp"
#include "io/uring_reader.hpp"

namespace mars {
namespace {
constexpr std::string_view magic = "MARSTXT1";
// Eight magic bytes, an eight-byte count, 32 ASCII bundle ID bytes, then the offset table.
constexpr size_t header_size = 48;
constexpr size_t bundle_id_size = 32;
static_assert(std::endian::native == std::endian::little);

uint64_t load_offset(const char* bytes) {
    uint64_t offset;
    std::memcpy(&offset, bytes, sizeof(offset));
    return offset;
}

void read_exact(int fd, uint64_t offset, char* dst, size_t bytes) {
    while (bytes) {
        const auto n = pread(fd, dst, std::min(bytes, size_t(INT_MAX)), off_t(offset));
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            throw std::system_error(
                n < 0 ? errno : EIO, std::generic_category(), "reading passages");
        dst += n;
        bytes -= size_t(n);
        offset += uint64_t(n);
    }
}
}  // namespace

struct passage_reader::impl {
    int fd = -1;
    void* offsets = MAP_FAILED;
    size_t documents = 0, data_start = 0;
    uint64_t data_bytes = 0;
    std::mutex mutex;
    std::unique_ptr<io::uring_reader> ring;
    bool ring_unavailable = false;

    ~impl() {
        ring.reset();
        if (offsets != MAP_FAILED)
            munmap(offsets, data_start);
        if (fd >= 0)
            close(fd);
    }

    uint64_t offset(size_t id) const {
        return load_offset(static_cast<const char*>(offsets) + header_size + id * sizeof(uint64_t));
    }

    void open(const std::string& path, const std::string& bundle_id, size_t expected) {
        fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0)
            throw std::system_error(errno, std::generic_category(), "opening passages: " + path);
        struct stat statbuf {};
        if (fstat(fd, &statbuf) < 0)
            throw std::system_error(errno, std::generic_category(), "sizing passages: " + path);
        if (!S_ISREG(statbuf.st_mode) || statbuf.st_size < off_t(header_size))
            throw io_error("invalid passage header: " + path);

        std::array<char, header_size> header;
        read_exact(fd, 0, header.data(), header.size());
        if (std::string_view(header.data(), magic.size()) != magic)
            throw io_error("invalid passage format: " + path);
        if (std::string_view(header.data() + 16, bundle_id_size) != bundle_id)
            throw io_error("the passage store at " + path + " belongs to a different index");
        if (load_offset(header.data() + 8) != expected ||
            expected >= (std::numeric_limits<size_t>::max() - header_size) / sizeof(uint64_t))
            throw io_error("invalid passage count: " + path);

        documents = expected;
        data_start = header_size + (documents + 1) * sizeof(uint64_t);
        if (uint64_t(statbuf.st_size) < data_start)
            throw io_error("truncated passage offset table: " + path);
        data_bytes = uint64_t(statbuf.st_size) - data_start;
        offsets = mmap(nullptr, data_start, PROT_READ, MAP_SHARED, fd, 0);
        if (offsets == MAP_FAILED)
            throw std::system_error(
                errno, std::generic_category(), "mapping passage offsets: " + path);
        if (offset(0) != 0 || offset(documents) != data_bytes)
            throw io_error("invalid passage offset table: " + path);
    }

    void init_ring() {
        if (ring || ring_unavailable)
            return;
        try {
            // Buffered reads support unaligned text ranges and share the kernel's page cache.
            ring = std::make_unique<io::uring_reader>(io::uring_options{.timing = false});
        } catch (const std::system_error& error) {
            const int code = error.code().value();
            if (code != ENOSYS && code != EOPNOTSUPP && code != EPERM && code != EACCES)
                throw;
            ring_unavailable = true;
        }
    }

    std::vector<std::string> read(const std::vector<int64_t>& ids) {
        auto texts = std::make_shared<std::vector<std::string>>(ids.size());
        std::vector<uint64_t> starts(ids.size());
        size_t nonempty = 0;
        for (size_t i = 0; i < ids.size(); ++i) {
            const int64_t id = ids[i];
            if (id < 0 || uint64_t(id) >= documents)
                throw invalid_argument_error("passage document ID out of range: " +
                                             std::to_string(id));
            const uint64_t begin = offset(size_t(id)), end = offset(size_t(id) + 1);
            if (begin > end || end > data_bytes)
                throw io_error("invalid offsets for passage " + std::to_string(id));
            starts[i] = data_start + begin;
            (*texts)[i].resize(size_t(end - begin));
            nonempty += begin != end;
        }

        if (nonempty > 1) {
            // No single-issuer option: any caller can drive the ring while holding this lock.
            std::lock_guard lock(mutex);
            init_ring();
            if (ring) {
                auto complete = [&] {
                    const auto done = ring->wait();
                    if (done.result < 0)
                        throw std::system_error(
                            -done.result, std::generic_category(), "io_uring passage read");
                    const size_t n = size_t(done.result);
                    if (n < done.bytes)
                        read_exact(fd,
                                   starts[done.tag] + n,
                                   (*texts)[done.tag].data() + n,
                                   done.bytes - n);
                };
                try {
                    for (size_t i = 0; i < ids.size(); ++i) {
                        auto& text = (*texts)[i];
                        if (text.empty())
                            continue;
                        if (text.size() > INT_MAX) {
                            read_exact(fd, starts[i], text.data(), text.size());
                            continue;
                        }
                        while (!ring->can_submit(text.size()))
                            complete();
                        ring->enqueue(fd, text.data(), text.size(), starts[i], i, texts);
                    }
                    while (ring->outstanding())
                        complete();
                } catch (...) {
                    ring.reset();  // Drain before letting anyone reuse the queue or its buffers.
                    throw;
                }
                return std::move(*texts);
            }
        }
        for (size_t i = 0; i < ids.size(); ++i)
            read_exact(fd, starts[i], (*texts)[i].data(), (*texts)[i].size());
        return std::move(*texts);
    }
};

passage_reader::passage_reader(const std::string& path,
                               const std::string& bundle_id,
                               size_t documents)
    : state_(std::make_unique<impl>()) {
    api::guarded([&] { state_->open(path, bundle_id, documents); });
}

passage_reader::~passage_reader() = default;

std::vector<std::string> passage_reader::read(const std::vector<int64_t>& ids) {
    return api::guarded([&] { return state_->read(ids); });
}
}  // namespace mars
