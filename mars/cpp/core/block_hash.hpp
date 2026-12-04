#pragma once
// Identity hash of large arrays: FNV-1a over fixed 4 MiB blocks in parallel, then over the byte
// count and the block hashes. The value depends only on the bytes, not on the thread count. The
// IVF, flat and residual headers record it to tie each file to the index it was built from.
#include <omp.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mars {
// 64-bit FNV-1a over `bytes` bytes, continuing from the hash h.
inline uint64_t fnv1a(const void* data, size_t bytes, uint64_t h = 14695981039346656037ULL) {
    auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline uint64_t block_hash(const void* data, size_t bytes) {
    constexpr size_t block = size_t(4) << 20;
    const size_t blocks = (bytes + block - 1) / block;
    std::vector<uint64_t> hashes(blocks);
    auto* p = static_cast<const uint8_t*>(data);
#pragma omp parallel for schedule(static) if (blocks > 1)
    for (size_t b = 0; b < blocks; ++b)
        hashes[b] = fnv1a(p + b * block, std::min(block, bytes - b * block));
    const uint64_t length = bytes;
    return fnv1a(hashes.data(), blocks * sizeof(uint64_t), fnv1a(&length, sizeof(length)));
}
}  // namespace mars
