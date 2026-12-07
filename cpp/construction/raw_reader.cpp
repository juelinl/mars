#include "construction/raw_reader.hpp"
#include <fcntl.h>
#include <immintrin.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <new>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace mars::construction {
namespace {
// A .npy file's header (format 1.0, 2.0 or 3.0): magic "\x93NUMPY", the version, the header length
// (uint16 for 1.0, uint32 after), then a Python dict literal such as
// {'descr': '<f2', 'fortran_order': False, 'shape': (2555741598, 128), }. Returns false unless the
// file starts with the magic; throws when it does but is not a C-order 2-D float16 or float32 array.
bool read_npy_header(int fd,
                     const std::string& path,
                     size_t& rows,
                     size_t& cols,
                     size_t& value_bytes,
                     size_t& data_offset) {
    unsigned char head[12];
    if (pread(fd, head, sizeof(head), 0) != ssize_t(sizeof(head)) ||
        std::memcmp(head, "\x93NUMPY", 6))
        return false;
    const unsigned major = head[6];
    size_t length = 0, at = 0;
    if (major == 1) {
        length = size_t(head[8]) | size_t(head[9]) << 8;
        at = 10;
    } else if (major == 2 || major == 3) {
        length = size_t(head[8]) | size_t(head[9]) << 8 | size_t(head[10]) << 16 |
                 size_t(head[11]) << 24;
        at = 12;
    } else {
        throw std::runtime_error("unsupported .npy version " + std::to_string(major) + ": " + path);
    }
    std::string dict(length, ' ');
    if (pread(fd, dict.data(), length, off_t(at)) != ssize_t(length))
        throw std::runtime_error("short .npy header: " + path);
    data_offset = at + length;
    if (dict.find("'descr': '<f2'") != std::string::npos)
        value_bytes = 2;
    else if (dict.find("'descr': '<f4'") != std::string::npos)
        value_bytes = 4;
    else
        throw std::runtime_error(".npy embeddings must be little-endian float16 or float32: " +
                                 path);
    if (dict.find("'fortran_order': False") == std::string::npos)
        throw std::runtime_error(".npy embeddings must be in C order: " + path);
    const size_t shape = dict.find("'shape': ("), open_paren = dict.find('(', shape),
                 comma = dict.find(',', open_paren), close_paren = dict.find(')', open_paren);
    if (shape == std::string::npos || comma == std::string::npos || close_paren < comma)
        throw std::runtime_error(".npy embeddings must be a 2-D array (rows, dimension): " + path);
    const int64_t r = std::stoll(dict.substr(open_paren + 1, comma - open_paren - 1)),
                  c = std::stoll(dict.substr(comma + 1, close_paren - comma - 1));
    if (r <= 0 || c <= 0)
        throw std::runtime_error("bad .npy shape: " + path);
    rows = size_t(r);
    cols = size_t(c);
    return true;
}
}  // namespace

raw_file::raw_file(const std::string& path) : fd_(open(path.c_str(), O_RDONLY)) {
    if (fd_ < 0)
        throw std::runtime_error("cannot open " + path);
    bytes_ = std::filesystem::file_size(path);
    try {
        if (read_npy_header(fd_, path, n_, d_, value_bytes_, data_offset_)) {
            if (bytes_ != data_offset_ + n_ * d_ * value_bytes_)
                throw std::runtime_error(".npy size does not match its shape: " + path);
        } else {
            // The earlier raw format: int32 count, int32 dimension, then the rows; float32 or
            // float16, told apart by the file size.
            int32_t header[2];
            if (pread(fd_, header, 8, 0) != 8 || header[0] <= 0 || header[1] <= 0)
                throw std::runtime_error("bad raw header " + path);
            n_ = size_t(header[0]);
            d_ = size_t(header[1]);
            data_offset_ = 8;
            if (bytes_ == 8 + n_ * d_ * 2)
                value_bytes_ = 2;
            else if (bytes_ != 8 + n_ * d_ * 4)
                throw std::runtime_error(
                    "raw file size mismatch (neither float32 nor float16 rows) " + path);
        }
    } catch (...) {
        close(fd_);
        throw;
    }
    direct_ = open(path.c_str(), O_RDONLY | O_DIRECT);
}

raw_file::~raw_file() {
    close(fd_);
    if (direct_ >= 0)
        close(direct_);
}

namespace {
void reserve(std::unique_ptr<char, raw_chunk::release>& buffer, size_t& capacity, size_t bytes) {
    if (capacity >= bytes)
        return;
    buffer.reset(static_cast<char*>(std::aligned_alloc(4096, (bytes + 4095) / 4096 * 4096)));
    if (!buffer)
        throw std::bad_alloc();
    capacity = bytes;
}

// Converts float16 to float32 (exactly), one thread per 4 Mi values and at most 16 threads.
void widen(const uint16_t* in, float* out, size_t values) {
    const size_t workers = std::clamp<size_t>(values >> 22, 1, 16),
                 per = (values / workers + 15) / 16 * 16;
    std::vector<std::thread> threads;
    for (size_t w = 0; w < workers; ++w)
        threads.emplace_back([=] {
            const size_t a = std::min(values, w * per), b = std::min(values, a + per);
            size_t i = a;
            // vcvtph2ps converts 16 halves to 16 floats per step; the tail goes one at a time.
            for (; i + 16 <= b; i += 16)
                _mm512_storeu_ps(
                    out + i,
                    _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i))));
            for (; i < b; ++i)
                out[i] = _cvtsh_ss(in[i]);
        });
    for (auto& thread : threads)
        thread.join();
}
}  // namespace

// Reads the 4 KiB aligned byte range that covers the rows, in 32 MiB pieces on up to 8 threads.
// The range ends on a page boundary past the end of the file, so the last read can come back short.
void raw_file::read(size_t first, size_t count, raw_chunk& out) const {
    constexpr size_t align = 4096, piece = size_t(32) << 20;
    const size_t vb = value_bytes_, begin = data_offset_ + first * d_ * vb,
                 end = begin + count * d_ * vb;
    const size_t lo = begin / align * align, hi = std::min((end + align - 1) / align * align,
                                                           (bytes_ + align - 1) / align * align);
    auto& target = vb == 2 ? out.half : out.buffer;
    reserve(target, vb == 2 ? out.half_capacity : out.capacity, hi - lo);
    const int fd = direct_ >= 0 ? direct_ : fd_;
    const size_t pieces = (hi - lo + piece - 1) / piece, workers = std::min<size_t>(8, pieces);
    std::vector<std::thread> threads;
    std::atomic<bool> failed{false};
    for (size_t w = 0; w < workers; ++w)
        threads.emplace_back([&, w] {
            for (size_t p = w; p < pieces && !failed; p += workers) {
                size_t at = lo + p * piece;
                const size_t stop = std::min(hi, at + piece);
                while (at < stop) {
                    const ssize_t got = pread(fd, target.get() + (at - lo), stop - at, off_t(at));
                    if (got <= 0) {  // end of file or error: an error only before the rows' end
                        if (at < end)
                            failed = true;
                        break;
                    }
                    at += size_t(got);
                }
            }
        });
    for (auto& thread : threads)
        thread.join();
    if (failed)
        throw std::runtime_error("raw read failed");
    if (vb == 2) {
        reserve(out.buffer, out.capacity, count * d_ * sizeof(float));
        widen(reinterpret_cast<const uint16_t*>(out.half.get() + (begin - lo)),
              reinterpret_cast<float*>(out.buffer.get()),
              count * d_);
        out.rows = reinterpret_cast<const float*>(out.buffer.get());
        return;
    }
    out.rows = reinterpret_cast<const float*>(out.buffer.get() + (begin - lo));
}
}  // namespace mars::construction
