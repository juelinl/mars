#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace mars {

// RaBitQ encoders for one rotated vector. A full code has 1 + ex_bits bits per dimension: the
// sign bit (the one-bit code) on top of an ex_bits-bit magnitude level.

// Packs 0/1 values into 64-bit words, least significant bit first. length is a multiple of 64.
void pack_binary(const int* binary_code, uint64_t* compact_code, size_t length);

// The one-bit code (1 where the coordinate is positive, packed as pack_binary) and its factor
// 1 / <o_bar, o>, which is 0 for a zero vector.
void encode_one_bit(const float* rotated_data, size_t dim, uint64_t* one_bit_code, float* factor);

// The heap search for the ex-code scale t (see rescale.hpp); o_abs is |o| / ||o||.
double best_rescale_factor(const float* unit_magnitudes, size_t dim, size_t ex_bits);

// How quantize_ex finds the scale: sorted (exact, the default) and heap give the same codes;
// grid is approximate and faster.
enum class scale_search {
    kSorted,
    kHeap,
    kGrid
};
scale_search parse_scale_search(const std::string& name);  // sorted | heap | grid

// The ex_bits-bit level of every dimension, one byte each, complemented for negative
// coordinates. A zero vector gets all-zero levels.
void quantize_ex(const float* rotated_data,
                 uint8_t* ex_code,
                 size_t dim,
                 size_t ex_bits,
                 scale_search search = scale_search::kSorted);

// The packed ex_bits-bit levels (RaBitQ's packing) and the factor 1 / <o_bar, o> of the full
// code, which is 0 for a zero vector.
void encode_ex_bits(
    const float* rotated_data, size_t dim, size_t ex_bits, uint8_t* compact_ex_code, float* factor);

}  // namespace mars
