#pragma once
// The corpus the document-to-document Chamfer kernels score (chamfer.hpp). It uses no
// intrinsics, so code compiled without the kernels' instruction sets (construction/knn_graph.cpp)
// can build and hold one.
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mars::kernels::chamfer {
// kDim: the token dimension the kernels are written for (D in the formulas of chamfer.hpp).
constexpr size_t kDim = 128, kCandidates = 32;

struct corpus {
    size_t docs = 0;
    // Each document's first token and its length; documents are padded to multiples of 16 tokens.
    std::vector<size_t> first_token, length;
    // Sign bits: dims 0-63, 64-127, least significant bit first.
    std::vector<uint64_t> signs_low, signs_high;
    // 1 / gamma per token; the kernels derive 1 / gamma / kDim and each code's popcount.
    std::vector<float> inverse_gamma;
    // The LUT kernel's transposed codes (construction/knn_lut.cpp), empty otherwise: byte j of
    // document d's padded token t at 16 * start[d] + j * padded_len + t, where padded_len is len
    // rounded up to 16.
    std::vector<uint8_t> transposed_codes;
};
}  // namespace mars::kernels::chamfer
