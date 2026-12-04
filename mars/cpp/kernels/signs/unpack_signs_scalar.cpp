// Scalar reference of unpack_signs.hpp.
#include "kernels/signs/unpack_signs.hpp"

namespace mars::kernels {
void unpack_packed_signs_scalar(
    const uint8_t* blocks, size_t stride, size_t first, size_t count, uint8_t* output) {
    for (size_t t = 0; t < count; ++t) {
        const size_t token = first + t, lane = token % 32;
        // Lanes interleave within a codebook's 16 bytes: lane l sits in byte
        // 2 (l % 8) + (l % 16) / 8, in the low nibble for lanes 0-15, the high one for 16-31.
        const size_t column = 2 * (lane % 8) + (lane % 16) / 8;
        const unsigned shift = lane >= 16 ? 4 : 0;
        const auto* block = blocks + (token / 32) * stride * 32;
        for (size_t b = 0; b < stride; ++b)
            output[t * stride + b] = ((block[b * 32 + column] >> shift) & 15) |
                                     (((block[b * 32 + column + 16] >> shift) & 15) << 4);
    }
}
}  // namespace mars::kernels
