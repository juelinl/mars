#pragma once
// Reader of raw token embeddings: a .npy file (a C-order 2-D array of rows x dimension, dtype <f2 or
// <f4; any size, since NumPy's shape is 64-bit), or the earlier raw format (int32 count, int32
// dimension, then the rows as float32 or float16, told apart by the file size; up to 2^31 - 1 rows).
// Rows are read in chunks with O_DIRECT, each chunk split into 32 MiB reads on parallel threads,
// because a single buffered stream does not reach the drive's bandwidth. Falls back to buffered reads
// where O_DIRECT is unsupported. Float16 rows are widened to float32 as they are read, so a build
// from them equals the build from the float32 file that holds the same values.
#include <cstddef>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>

namespace mars::construction {
// One chunk of rows as float32. The buffers are 4 KiB aligned for O_DIRECT and reused across reads;
// `rows` points at the chunk's first row inside `buffer`.
struct raw_chunk {
    struct release {
        void operator()(char* p) const { std::free(p); }
    };

    std::unique_ptr<char, release> buffer;
    size_t capacity = 0;
    std::unique_ptr<char, release> half;  // float16 files: the rows as read, before widening
    size_t half_capacity = 0;
    const float* rows = nullptr;
};

// An open raw embedding file of n() rows of d() values.
class raw_file {
public:
    explicit raw_file(const std::string& path);
    ~raw_file();
    raw_file(const raw_file&) = delete;
    raw_file& operator=(const raw_file&) = delete;

    size_t n() const { return n_; }

    size_t d() const { return d_; }

    bool half() const { return value_bytes_ == 2; }  // float16 rows

    // Reads rows [first, first + count) into `out` as float32. Throws on a failed read.
    void read(size_t first, size_t count, raw_chunk& out) const;

private:
    int fd_, direct_ = -1;
    size_t n_ = 0, d_ = 0, bytes_ = 0, value_bytes_ = 4,
           data_offset_ = 8;  // rows start at data_offset_
};

// Calls process(first, count, rows) on each chunk of `chunk` rows in order while the next chunk is
// read in the background. Two buffers alternate, so `rows` is valid only during the call.
template <class F>
void stream(const raw_file& raw, size_t chunk, F&& process) {
    raw_chunk buffers[2];
    const size_t chunks = (raw.n() + chunk - 1) / chunk;
    auto fetch = [&](size_t c) {
        raw.read(c * chunk, std::min(chunk, raw.n() - c * chunk), buffers[c % 2]);
    };
    auto next = std::async(std::launch::async, fetch, size_t(0));
    for (size_t c = 0; c < chunks; ++c) {
        next.get();
        if (c + 1 < chunks)
            next = std::async(std::launch::async, fetch, c + 1);
        process(c * chunk, std::min(chunk, raw.n() - c * chunk), buffers[c % 2].rows);
    }
}
}  // namespace mars::construction
