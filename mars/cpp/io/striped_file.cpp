#include "io/striped_file.hpp"
#include <fcntl.h>
#include <fmt/format.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

namespace mars::io {
using namespace fmt::literals;

namespace {
int open_or_throw(const std::string& path, int flags) {
    const int fd = ::open(path.c_str(), flags | O_CLOEXEC);
    if (fd < 0)
        throw std::system_error(errno, std::generic_category(), "open " + path);
    return fd;
}

uint64_t size_of(int fd, const std::string& path) {
    struct stat st {};

    if (fstat(fd, &st))
        throw std::system_error(errno, std::generic_category(), "fstat " + path);
    return uint64_t(st.st_size);
}
}  // namespace

bool has_stripes(const std::string& path) {
    return ::access((path + ".stripes").c_str(), R_OK) == 0;
}

striped_handle::striped_handle(const std::string& path, int flags) {
    try {
        if (!has_stripes(path)) {
            view_.fds.push_back(open_or_throw(path, flags));
            size_ = size_of(view_.fds[0], path);
            return;
        }
        std::ifstream in(path + ".stripes");
        std::string word;
        uint64_t stripe = 0;
        if (!(in >> word >> stripe) || word != "stripe" || !stripe || stripe % 4096)
            throw std::runtime_error(
                path + ".stripes: first line must be 'stripe <bytes>', a multiple of 4096");
        const auto slash = path.rfind('/');
        const std::string dir = slash == std::string::npos ? "." : path.substr(0, slash);
        auto resolve = [&](const std::string& p) {
            return p[0] == '/' ? p : dir + "/" + p;
        };
        std::string shard, map_path;
        while (in >> shard) {
            if (shard == "map") {
                if (!(in >> map_path))
                    throw std::runtime_error(path + ".stripes: 'map' needs a file");
                continue;
            }
            const std::string p = resolve(shard);
            view_.fds.push_back(open_or_throw(p, flags));
            size_ += size_of(view_.fds.back(), p);
        }
        if (view_.fds.size() < 2)
            throw std::runtime_error(path + ".stripes: needs at least two shards");
        if (view_.fds.size() > 255)
            throw std::runtime_error(path + ".stripes: at most 255 shards");
        view_.stripe = stripe;
        if (!map_path.empty()) {
            std::ifstream m(resolve(map_path), std::ios::binary);
            shard_.assign(std::istreambuf_iterator<char>(m), std::istreambuf_iterator<char>());
            if (shard_.empty())
                throw std::runtime_error(path + ".stripes: empty or unreadable unit map");
            std::vector<uint32_t> count(view_.fds.size(), 0);
            local_.resize(shard_.size());
            for (size_t u = 0; u < shard_.size(); ++u) {
                if (shard_[u] >= view_.fds.size())
                    throw std::runtime_error(path + ".stripes: unit map names a missing shard");
                local_[u] = count[shard_[u]]++;
            }
            view_.unit_shard = shard_.data();
            view_.unit_local = local_.data();
            view_.units = shard_.size();
        }
    } catch (...) {
        close_all();
        throw;
    }
}

striped_handle::~striped_handle() {
    close_all();
}

striped_handle::striped_handle(striped_handle&& o) noexcept
    : view_(std::move(o.view_)),
      size_(o.size_),
      shard_(std::move(o.shard_)),
      local_(std::move(o.local_)) {
    o.view_.fds.clear();
    o.view_.unit_shard = nullptr;
    o.view_.unit_local = nullptr;
    view_.unit_shard = shard_.empty() ? nullptr : shard_.data();
    view_.unit_local = local_.empty() ? nullptr : local_.data();
}

striped_handle& striped_handle::operator=(striped_handle&& o) noexcept {
    if (this != &o) {
        close_all();
        view_ = std::move(o.view_);
        size_ = o.size_;
        shard_ = std::move(o.shard_);
        local_ = std::move(o.local_);
        o.view_.fds.clear();
        o.view_.unit_shard = nullptr;
        o.view_.unit_local = nullptr;
        view_.unit_shard = shard_.empty() ? nullptr : shard_.data();
        view_.unit_local = local_.empty() ? nullptr : local_.data();
    }
    return *this;
}

void striped_handle::close_all() {
    for (int fd : view_.fds)
        if (fd >= 0)
            ::close(fd);
    view_.fds.clear();
}

void pread_striped(const striped_file& file, void* dst, size_t bytes, uint64_t offset) {
    file.for_each_piece(offset, bytes, [&](int fd, uint64_t at, size_t n, size_t into) {
        auto* p = static_cast<uint8_t*>(dst) + into;
        while (n) {
            const auto r = ::pread(fd, p, n, off_t(at));
            if (r < 0 && errno == EINTR)
                continue;
            if (r < 0)
                throw std::system_error(errno, std::generic_category(), "striped pread");
            if (r == 0)
                throw std::runtime_error("striped pread: unexpected end of file");
            p += r;
            n -= size_t(r);
            at += uint64_t(r);
        }
    });
}

std::string shard_path(const std::string& root,
                       const std::string& bundle_dir,
                       const std::string& relative) {
    namespace fs = std::filesystem;
    const fs::path dir = fs::path(bundle_dir).lexically_normal();
    const std::string name = (dir.has_filename() ? dir : dir.parent_path()).filename().string();
    return (fs::path(root) / name / relative).string();
}

striped_writer::striped_writer(const std::string& path,
                               const std::vector<std::string>& shards,
                               uint64_t unit,
                               size_t threads,
                               size_t batch)
    : path_(path),
      files_(shards.empty() ? std::vector<std::string>{path} : shards),
      striped_(!shards.empty()),
      threads_(threads),
      batch_(batch),
      started_(std::chrono::steady_clock::now()) {
    namespace fs = std::filesystem;
    if (striped_ && (shards.size() < 2 || shards.size() > 255))
        throw std::invalid_argument("write_striped: 2..255 shards (or none)");
    if (striped_ && (!unit || unit % 4096))
        throw std::invalid_argument("write_striped: the unit must be a multiple of 4096");
    unit_ = unit;
    // One file: written in 8 MiB pieces in parallel, as a stripe of one shard.
    piece_ = striped_ ? unit : uint64_t(8) << 20;
    const size_t n = files_.size();
    direct_.assign(n, -1);
    buffered_.assign(n, -1);
    try {
        for (size_t s = 0; s < n; ++s) {
            fs::create_directories(fs::path(files_[s]).parent_path());
            buffered_[s] = ::open(files_[s].c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
            if (buffered_[s] < 0)
                throw std::system_error(errno, std::generic_category(), "create " + files_[s]);
            direct_[s] =
                ::open(files_[s].c_str(), O_WRONLY | O_DIRECT | O_CLOEXEC);  // -1: no O_DIRECT here
        }
    } catch (...) {
        close_all();
        throw;
    }
    if (!threads_)
        threads_ =
            std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), 4 * n));
}

striped_writer::~striped_writer() {
    close_all();
}

void striped_writer::close_all() {
    for (int fd : direct_)
        if (fd >= 0)
            ::close(fd);
    for (int fd : buffered_)
        if (fd >= 0)
            ::close(fd);
    direct_.assign(direct_.size(), -1);
    buffered_.assign(buffered_.size(), -1);
}

void striped_writer::write(uint64_t offset, const uint8_t* data, uint64_t bytes) {
    if (reinterpret_cast<uintptr_t>(data) % 4096)
        throw std::invalid_argument("write_striped: data must be 4 KiB aligned");
    if (offset % piece_)
        throw std::invalid_argument("striped_writer: offsets must be multiples of the unit");
    if (!bytes)
        return;
    const size_t n = files_.size();
    // Logical units [u0, u1) of this range. Shard s holds units s, s + n, ... back to back, unit u
    // at local index k = u / n.
    const uint64_t u0 = offset / piece_, u1 = (offset + bytes + piece_ - 1) / piece_;
    const uint64_t end = offset + bytes;
    // Work items: `batch` consecutive units of one shard (consecutive in the shard file), with
    // successive items on successive shards.
    const uint64_t k0 = u0 / n, k1 = (u1 - 1) / n + 1, batches = (k1 - k0 + batch_ - 1) / batch_;
    const uint64_t items = batches * n;
    std::atomic<uint64_t> next{0};
    std::atomic<bool> failed{false};
    std::string error;
    std::mutex error_mutex;
    auto worker = [&] {
        std::vector<iovec> iov;
        try {
            for (uint64_t item; !failed && (item = next.fetch_add(1)) < items;) {
                const size_t s = size_t(item % n);
                const uint64_t first_local = k0 + (item / n) * batch_;  // shard-local unit index
                iov.clear();
                uint64_t shard_offset = 0, tail = 0;
                const uint8_t* tail_data = nullptr;
                for (uint64_t k = first_local; k < std::min(first_local + batch_, k1); ++k) {
                    const uint64_t u = k * n + s;  // logical unit
                    if (u < u0)
                        continue;
                    if (u >= u1)
                        break;
                    if (iov.empty() && !tail)
                        shard_offset = k * piece_;
                    const uint64_t begin = u * piece_,
                                   len = std::min<uint64_t>(piece_, end - begin);
                    const uint64_t aligned = len / 4096 * 4096;
                    if (aligned)
                        iov.push_back(
                            {const_cast<uint8_t*>(data + (begin - offset)), size_t(aligned)});
                    if (aligned < len) {  // the file's last bytes (only in its last unit)
                        tail = len - aligned;
                        tail_data = data + (begin - offset) + aligned;
                    }
                }
                const int fd = direct_[s] >= 0 ? direct_[s] : buffered_[s];
                uint64_t at_offset = shard_offset;
                size_t at = 0;
                while (at < iov.size()) {  // pwritev may write less: advance through the vector
                    const ssize_t w = ::pwritev(fd,
                                                iov.data() + at,
                                                int(std::min<size_t>(iov.size() - at, 1024)),
                                                off_t(at_offset));
                    if (w < 0 && errno == EINTR)
                        continue;
                    if (w <= 0)
                        throw std::system_error(
                            errno, std::generic_category(), "write " + files_[s]);
                    at_offset += uint64_t(w);
                    for (size_t left = size_t(w); left;) {
                        if (left >= iov[at].iov_len) {
                            left -= iov[at].iov_len;
                            ++at;
                        } else {
                            iov[at].iov_base = static_cast<uint8_t*>(iov[at].iov_base) + left;
                            iov[at].iov_len -= left;
                            left = 0;
                        }
                    }
                }
                for (uint64_t done = 0; done < tail;) {
                    const ssize_t w = ::pwrite(
                        buffered_[s], tail_data + done, tail - done, off_t(at_offset + done));
                    if (w < 0 && errno == EINTR)
                        continue;
                    if (w <= 0)
                        throw std::system_error(
                            errno, std::generic_category(), "write " + files_[s]);
                    done += uint64_t(w);
                }
            }
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!failed.exchange(true))
                error = e.what();
        }
    };
    std::vector<std::thread> pool;
    for (size_t t = 0; t < std::min<uint64_t>(threads_, items); ++t)
        pool.emplace_back(worker);
    for (auto& t : pool)
        t.join();
    if (failed)
        throw std::runtime_error(error);
}

double striped_writer::finish() {
    namespace fs = std::filesystem;
    for (size_t s = 0; s < files_.size(); ++s)
        if (::fdatasync(buffered_[s]))
            throw std::system_error(errno, std::generic_category(), "sync " + files_[s]);
    close_all();
    if (striped_) {
        std::string side = fmt::format("stripe {unit}\n", "unit"_a = unit_);
        for (const auto& f : files_)
            fmt::format_to(std::back_inserter(side),
                           "{file}\n",
                           "file"_a = fs::absolute(f).lexically_normal().string());
        if (fs::path(path_).has_parent_path())
            fs::create_directories(fs::path(path_).parent_path());
        std::ofstream out(path_ + ".stripes");
        out << side;
        if (!out)
            throw std::runtime_error("cannot write " + path_ + ".stripes");
    }
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
}

double write_striped(const std::string& path,
                     const uint8_t* data,
                     uint64_t bytes,
                     const std::vector<std::string>& shards,
                     uint64_t unit,
                     size_t threads,
                     size_t batch) {
    striped_writer w(path, shards, unit, threads, batch);
    w.write(0, data, bytes);
    return w.finish();
}
}  // namespace mars::io
