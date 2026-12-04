#include "io/aligned_buffer_pool.hpp"
#include <algorithm>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>

namespace mars::io {
aligned_buffer::aligned_buffer(size_t n, uint32_t i) : capacity(n), id(i) {
    void* p = nullptr;
    if (posix_memalign(&p, 4096, n))
        throw std::bad_alloc();
    data = static_cast<unsigned char*>(p);
}

aligned_buffer::~aligned_buffer() {
    std::free(data);
}

struct aligned_buffer_pool_state {
    mutable std::mutex mutex;
    std::map<size_t, aligned_buffer*> free;
    aligned_buffer_pool::counters count;
    uint32_t next_id = 0;

    ~aligned_buffer_pool_state() {
        for (auto entry : free)
            while (entry.second) {
                auto* p = entry.second;
                entry.second = p->next;
                delete p;
            }
    }
};

size_t aligned_buffer_pool::capacity_for(size_t bytes) {
    if (bytes <= 512 * 1024) {
        size_t n = 4096;
        while (n < bytes)
            n *= 2;
        return n;
    }
    constexpr size_t mib = 1024 * 1024;
    if (bytes > std::numeric_limits<size_t>::max() - (mib - 1))
        throw std::length_error("aligned buffer capacity overflow");
    return (bytes + mib - 1) / mib * mib;
}

aligned_buffer_pool::aligned_buffer_pool()
    : state_(std::make_shared<aligned_buffer_pool_state>()) {}

aligned_buffer_handle aligned_buffer_pool::acquire(size_t bytes) {
    const auto capacity = capacity_for(bytes);
    aligned_buffer* item = nullptr;
    uint32_t id = 0;
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        auto& head = state_->free[capacity];
        if (head) {
            item = head;
            head = head->next;
            item->next = nullptr;
            ++state_->count.reuses;
        } else
            id = state_->next_id++;
    }
    // Allocation does not hold the pool mutex. Empty free-list entries are kept, so recycling
    // never needs to allocate metadata (the deleter is noexcept).
    const bool fresh = !item;
    if (fresh)
        item = new aligned_buffer(capacity, id);
    {
        std::lock_guard<std::mutex> lock(state_->mutex);
        auto& c = state_->count;
        c.in_use_bytes += capacity;
        c.peak_in_use_bytes = std::max(c.peak_in_use_bytes, c.in_use_bytes);
        if (fresh) {
            c.allocated_bytes += capacity;
            ++c.allocations;
        }
    }
    return aligned_buffer_handle(item, aligned_buffer_recycle{state_});
}

void aligned_buffer_recycle::operator()(aligned_buffer* p) const noexcept {
    if (!p)
        return;
    std::lock_guard<std::mutex> lock(owner->mutex);
    owner->count.in_use_bytes -= p->capacity;
    auto& head = owner->free.find(p->capacity)->second;
    p->next = head;
    head = p;
}

aligned_buffer_pool::counters aligned_buffer_pool::stats() const {
    std::lock_guard<std::mutex> lock(state_->mutex);
    return state_->count;
}
}  // namespace mars::io
