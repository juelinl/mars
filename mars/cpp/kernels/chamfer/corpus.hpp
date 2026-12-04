#pragma once
// The corpus the document-to-document Chamfer kernels score (chamfer.hpp). It uses no
// intrinsics, so code compiled without the kernels' instruction sets (construction/knn_graph.cpp)
// can build and hold one.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mars::kernels::chamfer {
// D: the token dimension the kernels are written for.
constexpr size_t D = 128, CAND = 32;

struct corpus {
    size_t docs = 0;
    // Each document's first token and its length; documents are padded to multiples of 16 tokens.
    std::vector<size_t> start, len;
    std::vector<float> f32;        // [token][D]
    std::vector<uint16_t> bf16;    // [token][D]
    std::vector<uint64_t> lo, hi;  // sign bits: dims 0-63, 64-127, least significant bit first
    // 1 / gamma per token; the kernels derive 1 / gamma / D and each code's popcount.
    std::vector<float> ginv;
    // The LUT kernel's transposed codes (construction/knn_lut.cpp), empty otherwise: byte j of
    // document d's padded token t at 16 * start[d] + j * padded_len + t, where padded_len is len
    // rounded up to 16.
    std::vector<uint8_t> tb;
};
}  // namespace mars::kernels::chamfer
