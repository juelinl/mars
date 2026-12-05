#pragma once
// Identity hash of large arrays: FNV-1a over fixed 4 MiB blocks in parallel, then over the byte
// count and the block hashes. The value depends only on the bytes, not on the thread count. The
// IVF, flat and residual headers record it to tie each file to the index it was built from.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// The blocks are hashed by an OpenMP loop. Code built without OpenMP would get a serial copy of this
// inline function, which the linker could then keep for every caller.
#ifndef _OPENMP
#error "core/block_hash.hpp needs OpenMP: include it only in modules that link OpenMP::OpenMP_CXX"
#endif

namespace mars {
// 64-bit FNV-1a over `bytes` bytes, continuing from `hash`.
inline uint64_t fnv1a(const void* data, size_t bytes, uint64_t hash = 14695981039346656037ULL) {
    auto* input = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < bytes; ++i) {
        hash ^= input[i];
        hash *= 1099511628211ULL;
    }
    return hash;
}

inline uint64_t block_hash(const void* data, size_t bytes) {
    constexpr size_t kBlock = size_t(4) << 20;
    const size_t blocks = (bytes + kBlock - 1) / kBlock;
    std::vector<uint64_t> hashes(blocks);
    auto* input = static_cast<const uint8_t*>(data);
#pragma omp parallel for schedule(static) if (blocks > 1)
    for (size_t block_index = 0; block_index < blocks; ++block_index)
        hashes[block_index] =
            fnv1a(input + block_index * kBlock, std::min(kBlock, bytes - block_index * kBlock));
    const uint64_t length = bytes;
    return fnv1a(hashes.data(), blocks * sizeof(uint64_t), fnv1a(&length, sizeof(length)));
}
}  // namespace mars
