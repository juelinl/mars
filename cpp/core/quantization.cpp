#include "core/quantization.hpp"
#include <stdexcept>

#include <algorithm>
#include <array>
#include <cmath>
#include <queue>
#include <vector>

#include "core/ordered_sum.hpp"
#include "core/rabitq/pack_excode.hpp"
#include "core/rescale.hpp"

namespace mars {

using namespace mars::rabitq;

namespace {
// Start of the heap search's range as a fraction of its end, per ex_bits (as in rescale.hpp).
constexpr std::array<float, 9> kTightStart = {
    0,
    0.15,
    0.20,
    0.52,
    0.59,
    0.71,
    0.75,
    0.77,
    0.81,
};
}  // namespace

// Dimension i + j goes to bit j of word i / 64.
void pack_binary(const int* __restrict__ binary_code,
                 uint64_t* __restrict__ compact_code,
                 size_t length) {
    constexpr size_t kTypeBits = sizeof(uint64_t) * 8;

    for (size_t i = 0; i < length; i += kTypeBits) {
        uint64_t level = 0;
        for (size_t j = 0; j < kTypeBits; ++j) {
            level |= (static_cast<uint64_t>(binary_code[i + j]) << j);
        }
        *compact_code = level;
        ++compact_code;
    }
}

void encode_one_bit(const float* rotated_data, size_t dim, uint64_t* one_bit_code, float* factor) {
    std::vector<int> binary_code(dim);
    for (size_t i = 0; i < dim; ++i)
        binary_code[i] = rotated_data[i] > 0 ? 1 : 0;
    pack_binary(binary_code.data(), one_bit_code, dim);

    // The factor 1 / <o_bar, o>, with the unnormalized o_bar = x_u - 1/2.
    const float cb = -((1 << 1) - 1) / 2.F;
    std::vector<float> xu_cb(dim);
    for (size_t i = 0; i < dim; ++i)
        xu_cb[i] = static_cast<float>(binary_code[i]) + cb;
    float ip_obar_o = ordered_dot(xu_cb.data(), rotated_data, dim);
    // <o_bar, o> = sum |o_i| / 2 is zero only for a zero vector (some corpora contain zero rows).
    // Its inner product with any query is 0, which factor 0 reproduces exactly.
    *factor = ip_obar_o != 0 ? 1.0F / ip_obar_o : 0.0F;
}

// Visits the level crossings scale = k / unit_magnitudes[d] in increasing order with a priority
// queue, updating the cosine incrementally, and returns the scale with the best cosine.
double best_rescale_factor(const float* unit_magnitudes, size_t dim, size_t ex_bits) {
    constexpr double kEps = 1e-5;
    constexpr int kExtraLevels = 10;
    double max_magnitude = *std::max_element(unit_magnitudes, unit_magnitudes + dim);

    double scale_end = static_cast<double>(((1 << ex_bits) - 1) + kExtraLevels) / max_magnitude;
    double scale_start = scale_end * kTightStart[ex_bits];

    std::vector<int> current_levels(dim);
    double norm_squared = static_cast<double>(dim) * 0.25;
    double dot = 0;

    for (size_t i = 0; i < dim; ++i) {
        int level = static_cast<int>((scale_start * unit_magnitudes[i]) + kEps);
        current_levels[i] = level;
        norm_squared += level * level + level;
        dot += (level + 0.5) * unit_magnitudes[i];
    }

    std::priority_queue<std::pair<double, size_t>,
                        std::vector<std::pair<double, size_t>>,
                        std::greater<>>
        next_crossings;

    for (size_t i = 0; i < dim; ++i) {
        next_crossings.emplace(static_cast<double>(current_levels[i] + 1) / unit_magnitudes[i], i);
    }

    double best_cosine = 0;
    double best_scale = 0;

    while (!next_crossings.empty()) {
        double current_scale = next_crossings.top().first;
        size_t updated_dimension = next_crossings.top().second;
        next_crossings.pop();

        current_levels[updated_dimension]++;
        int updated_level = current_levels[updated_dimension];
        norm_squared += 2 * updated_level;
        dot += unit_magnitudes[updated_dimension];

        double cosine = dot / std::sqrt(norm_squared);
        if (cosine > best_cosine) {
            best_cosine = cosine;
            best_scale = current_scale;
        }

        if (updated_level < (1 << ex_bits) - 1) {
            double next_scale =
                static_cast<double>(updated_level + 1) / unit_magnitudes[updated_dimension];
            if (next_scale < scale_end) {
                next_crossings.emplace(next_scale, updated_dimension);
            }
        }
    }

    return best_scale;
}

scale_search parse_scale_search(const std::string& name) {
    if (name == "sorted")
        return scale_search::kSorted;
    if (name == "heap")
        return scale_search::kHeap;
    if (name == "grid")
        return scale_search::kGrid;
    throw std::invalid_argument("scale search must be sorted, heap or grid: " + name);
}

void quantize_ex(
    const float* rotated_data, uint8_t* ex_code, size_t dim, size_t ex_bits, scale_search search) {
    if (std::none_of(rotated_data, rotated_data + dim, [](float x) { return std::abs(x) > 0; })) {
        std::fill(ex_code, ex_code + dim, uint8_t(0));  // a zero vector: no scale, factor 0
        return;
    }
    // |o| / ||o||, the norm summed in core/ordered_sum.hpp's order.
    const float norm = std::sqrt(ordered_squared_norm(rotated_data, dim));
    std::vector<float> unit_magnitudes(dim);
    for (size_t i = 0; i < dim; ++i)
        unit_magnitudes[i] = std::abs(rotated_data[i] / norm);

    constexpr double kEps = 1e-5;
    double scale;
    if (search == scale_search::kHeap) {
        scale = best_rescale_factor(unit_magnitudes.data(), dim, ex_bits);
    } else {
        thread_local std::vector<std::pair<double, uint32_t>> events;
        scale = search == scale_search::kGrid
                    ? rescale::grid_default(unit_magnitudes.data(), dim, ex_bits, events)
                    : rescale::sorted(unit_magnitudes.data(), dim, ex_bits, events);
    }

    std::vector<int> tmp_code(dim);
    for (size_t i = 0; i < dim; i++) {
        tmp_code[i] = static_cast<int>((scale * unit_magnitudes.data()[i]) + kEps);
        if (tmp_code[i] >= (1 << ex_bits)) {
            tmp_code[i] = (1 << ex_bits) - 1;
        }
        ex_code[i] = static_cast<uint8_t>(tmp_code[i]);
    }

    // Negative coordinates store the complement of their level, so the full code minus
    // (2^ex_bits - 1/2) reconstructs sign * (level + 1/2).
    int32_t mask = (1 << ex_bits) - 1;
    for (size_t j = 0; j < dim; ++j) {
        if (rotated_data[j] < 0) {
            uint8_t tmp = ex_code[j];
            ex_code[j] = (~tmp) & mask;
        }
    }
}

void encode_ex_bits(const float* rotated_data,
                    size_t dim,
                    size_t ex_bits,
                    uint8_t* compact_ex_code,
                    float* factor) {
    std::vector<uint8_t> ex_code(dim);
    quantize_ex(rotated_data, ex_code.data(), dim, ex_bits);

    // The factor 1 / <o_bar, o> of the full code: the sign bit on top of the level, centred by
    // -(2^ex_bits - 1/2).
    const float cb = -(static_cast<float>(1 << ex_bits) - 0.5F);
    std::vector<float> xu_cb(dim);
    for (size_t i = 0; i < dim; ++i) {
        const int total = int(ex_code[i]) + (static_cast<int>(rotated_data[i] >= 0) << ex_bits);
        xu_cb[i] = static_cast<float>(total) + cb;
    }
    float ip_obar_o = ordered_dot(xu_cb.data(), rotated_data, dim);
    *factor =
        ip_obar_o != 0 ? 1.0F / ip_obar_o : 0.0F;  // zero vector: factor 0, as in encode_one_bit

    quant::rabitq_impl::ex_bits::packing_rabitqplus_code(
        ex_code.data(), compact_ex_code, dim, ex_bits);
}

}  // namespace mars
