#pragma once
// Loading whole tier files into DRAM (the resident tiers): an uninitialized page-aligned buffer
// filled by parallel reads, O_DIRECT where the range is page aligned, so a load approaches the
// drives' bandwidth instead of one buffered stream into a zero-filled vector.
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>

namespace mars::io {
// An owned, aligned byte array whose contents start undefined (no zero fill).
class byte_buffer {
    struct release {
        void operator()(uint8_t* p) const { std::free(p); }
    };

    std::unique_ptr<uint8_t, release> data_;
    size_t size_ = 0;

public:
    byte_buffer() = default;
    // 4 KiB aligned, contents undefined. With set_huge_pages(true), buffers of 64 MiB or more are
    // 2 MiB aligned and advised as transparent huge pages, so that random record reads in a
    // resident tier miss the TLB far less.
    explicit byte_buffer(size_t bytes);

    uint8_t* data() { return data_.get(); }

    const uint8_t* data() const { return data_.get(); }

    size_t size() const { return size_; }

    bool empty() const { return size_ == 0; }
};

// Large byte_buffers on transparent huge pages (madvise; needs THP "madvise" or "always"). Off by
// default; set it before the buffers are allocated.
void set_huge_pages(bool on);
bool huge_pages();
// Reads bytes [offset, offset + bytes) of `path` (one file, or striped over drives:
// io/striped_file.hpp) into `dst` with `threads` readers (0: OpenMP's maximum) in 64 MiB chunks.
// Throws on a short read.
void bulk_read(
    const std::string& path, uint64_t offset, uint8_t* dst, size_t bytes, int threads = 0);
}  // namespace mars::io
