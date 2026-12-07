#pragma once
// Identity hash of large arrays: FNV-1a over fixed 4 MiB blocks in parallel, then over the byte
// count and the block hashes. The value depends only on the bytes, not on the team's size. The
// IVF, flat and residual headers record it to tie each file to the index it was built from.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#include "exec/team.hpp"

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

inline uint64_t block_hash(const void* data, size_t bytes, const exec::team& team) {
    constexpr size_t kBlock = size_t(4) << 20;
    const size_t blocks = (bytes + kBlock - 1) / kBlock;
    std::vector<uint64_t> hashes(blocks);
    auto* input = static_cast<const uint8_t*>(data);
    auto hash_block = [&](size_t block_index, size_t) {
        hashes[block_index] =
            fnv1a(input + block_index * kBlock, std::min(kBlock, bytes - block_index * kBlock));
    };
    if (blocks > 1)
        team.for_blocks(blocks, hash_block);
    else if (blocks == 1)
        hash_block(0, 0);
    const uint64_t length = bytes;
    return fnv1a(hashes.data(), blocks * sizeof(uint64_t), fnv1a(&length, sizeof(length)));
}
}  // namespace mars
