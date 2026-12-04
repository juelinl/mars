#pragma once
// A pool of page-aligned read buffers, recycled by size class, for the IVF partition loader
// (storage/partition_prefetch.hpp). A buffer returns to the pool when its last handle is dropped.
#include <cstddef>
#include <cstdint>
#include <memory>

namespace mars::io {
struct aligned_buffer_pool_state;

// One 4 KiB aligned buffer of `capacity` bytes; `next` links the pool's free list.
struct aligned_buffer {
    unsigned char* data = nullptr;
    size_t capacity = 0;
    aligned_buffer* next = nullptr;
    // Pool-wide identity, stable for the buffer's life; io_uring readers use it as the
    // registered-buffer slot. Buffers are freed only with their pool.
    uint32_t id = 0;
    explicit aligned_buffer(size_t, uint32_t id = 0);
    ~aligned_buffer();
    aligned_buffer(const aligned_buffer&) = delete;
};

// The handle's deleter: puts the buffer back on its pool's free list (the pool state outlives
// every handle).
struct aligned_buffer_recycle {
    std::shared_ptr<aligned_buffer_pool_state> owner;
    void operator()(aligned_buffer*) const noexcept;
};

using aligned_buffer_handle = std::unique_ptr<aligned_buffer, aligned_buffer_recycle>;

// acquire() reuses a free buffer of the request's size class or allocates a new one (no bound
// on the total). Buffers are 4 KiB aligned. Thread-safe.
class aligned_buffer_pool {
public:
    struct counters {
        size_t allocated_bytes = 0, in_use_bytes = 0, peak_in_use_bytes = 0;
        size_t allocations = 0, reuses = 0;
    };

    aligned_buffer_pool();
    aligned_buffer_handle acquire(size_t bytes);
    counters stats() const;
    // The size class of a request: a power of two from 4 KiB up to 512 KiB, whole MiB above.
    static size_t capacity_for(size_t bytes);

private:
    std::shared_ptr<aligned_buffer_pool_state> state_;
};
}  // namespace mars::io
