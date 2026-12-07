#pragma once
// A one-bit index for tests (search/one_bit_index.hpp), encoded directly from rows of floats: what
// mars_build does for a corpus, without the partition and the placement orders. The rotation is
// RaBitQ's FHT-Kac rotator with a random seed, as the tests have always used.
#include <memory>
#include <vector>
#include "core/quantization.hpp"
#include "core/rabitq/rotator.hpp"
#include "search/one_bit_index.hpp"

namespace mars::test {
// An index of `num_tokens` tokens of `dim` dimensions over `num_leaves` IVF leaves, with no codes
// yet (encode_rows) and no inverted lists (the test fills them).
inline one_bit_index test_one_bit_index(size_t num_tokens, size_t dim, size_t num_leaves) {
    one_bit_index index(
        num_tokens,
        num_leaves,
        rotation(std::unique_ptr<rabitq::Rotator<float>>(rabitq::choose_rotator<float>(
            dim, rabitq::RotatorType::FhtKacRotator, rabitq::round_up_to_multiple(dim, 64)))));
    index.codes.resize(num_tokens * index.shape.padded_dim / 8);
    index.factors.resize(num_tokens);
    return index;
}

// Rotates and encodes num_tokens rows of `dim` floats into the index's one-bit codes and factors.
inline void encode_rows(one_bit_index& index, const float* rows) {
    const size_t padded = index.shape.padded_dim;
#pragma omp parallel
    {
        std::vector<float> rotated(padded);
#pragma omp for
        for (size_t t = 0; t < index.shape.num_tokens; ++t) {
            index.rotation.rotate(rows + t * index.shape.dim, rotated.data());
            encode_one_bit(rotated.data(),
                           padded,
                           reinterpret_cast<uint64_t*>(index.codes.data() + t * padded / 8),
                           &index.factors[t]);
        }
    }
}
}  // namespace mars::test
