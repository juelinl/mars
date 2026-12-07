#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>
#include <vector>

namespace mars {

// An allocator whose allocations start on an `Alignment`-byte boundary (posix_memalign).
template <typename T, std::size_t Alignment>
class aligned_allocator {
public:
    using value_type = T;

    aligned_allocator() noexcept = default;

    template <typename U>
    aligned_allocator(const aligned_allocator<U, Alignment>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n == 0)
            return nullptr;
        void* ptr = nullptr;
        if (posix_memalign(&ptr, Alignment, n * sizeof(T)) != 0) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(ptr);
    }

    void deallocate(T* p, std::size_t) noexcept { std::free(p); }

    template <typename U>
    struct rebind {
        using other = aligned_allocator<U, Alignment>;
    };
};

template <typename T1, typename T2, std::size_t Alignment>
bool operator==(const aligned_allocator<T1, Alignment>&,
                const aligned_allocator<T2, Alignment>&) noexcept {
    return true;
}

template <typename T1, typename T2, std::size_t Alignment>
bool operator!=(const aligned_allocator<T1, Alignment>&,
                const aligned_allocator<T2, Alignment>&) noexcept {
    return false;
}

// A vector whose data starts on a cache line, as the AVX-512 aligned loads need.
template <typename T>
using aligned_vector_64 = std::vector<T, aligned_allocator<T, 64>>;

}  // namespace mars
