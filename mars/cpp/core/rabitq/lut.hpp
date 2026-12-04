// Derived from RaBitQ-Library (https://github.com/VectorDB-NTU/RaBitQ-Library, commit 3f23aef; Apache License 2.0,
// see LICENSE in this directory). Modified by the MARS authors: NOTICE.md lists the changes.

#pragma once

#include <cstddef>
#include <cstdint>
#include <algorithm>
#include <vector>

#include "core/rabitq/fastscan.hpp"
#include "core/rabitq/highacc_fastscan.hpp"
#include "core/rabitq/space.hpp"
#include "core/rabitq/v070.hpp"

namespace mars::rabitq {

template <typename T>
class Lut {
    static constexpr size_t kNumBits = 8;
    static constexpr size_t kNumBitsHacc = 16;
    static_assert(std::is_floating_point_v<T>, "T must be an floating type in Lut");

  private:
    size_t table_length_ = 0;
    std::vector<uint8_t> lut_;
    T delta_;
    T sum_vl_lut_;
    uint32_t max_sum_ = 0;  // the largest table sum any code reaches: each 16-entry table's maximum, summed

  public:
    explicit Lut() = default;
    explicit Lut(const T* rotated_query, size_t padded_dim, bool use_hacc = false)
        : table_length_(padded_dim << 2), lut_(table_length_ * (static_cast<int>(use_hacc) + 1)) {
        // quantize float lut
        std::vector<float> lut_float(table_length_);
        fastscan::pack_lut(padded_dim, rotated_query, lut_float.data());
        T vl_lut;
        T vr_lut;
        data_range(lut_float.data(), table_length_, vl_lut, vr_lut);
        // A constant table (a zero query row: XTR queries keep their padding rows as zeros) has no range; any
        // positive step quantizes it to all zeros and delta * sum + sum_vl stays exact, without dividing by zero.
        const T range = vr_lut - vl_lut;

        if (use_hacc) {
            delta_ = range > 0 ? range / ((1 << kNumBitsHacc) - 1) : T(1);

            // quantize float lut into uint16 then change to split table
            std::vector<uint16_t> lut_u16(table_length_);
            scalar_quantize(lut_u16.data(), lut_float.data(), table_length_, vl_lut, delta_);
            max_sum_ = table_max_sum(lut_u16.data());
            fastscan::transfer_lut_hacc(lut_u16.data(), padded_dim, lut_.data());
        } else {
            delta_ = range > 0 ? range / ((1 << kNumBits) - 1) : T(1);
            scalar_quantize(lut_.data(), lut_float.data(), table_length_, vl_lut, delta_);
            max_sum_ = table_max_sum(lut_.data());
        }

        size_t num_table = table_length_ / 16;
        sum_vl_lut_ = vl_lut * static_cast<float>(num_table);
    }
    // RaBitQ-Library v0.7.0's default 8-bit table (v070.hpp): the subset sums added in coordinate order, one global
    // range, round half away from zero with saturation; stored with MARS's LSB-first index. The same fields as the
    // constructor above, so every FastScan scorer reads it unchanged (refine kernel `rabitq-lut`).
    struct v070_tag {};
    Lut(const T* rotated_query, size_t padded_dim, v070_tag) : table_length_(padded_dim << 2), lut_(table_length_) {
        static_assert(std::is_same_v<T, float>, "the v0.7.0 table is float");
        std::vector<float> lut_float(table_length_);
        v070::pack_lut(padded_dim, rotated_query, lut_float.data());
        T vl_lut;
        T vr_lut;
        data_range(lut_float.data(), table_length_, vl_lut, vr_lut);
        const T range = vr_lut - vl_lut;  // a constant table: delta 1, as above (the release would divide by zero)
        delta_ = range > 0 ? range / ((1 << kNumBits) - 1) : T(1);
        v070::quantize_u8(lut_.data(), lut_float.data(), table_length_, vl_lut, delta_);
        max_sum_ = table_max_sum(lut_.data());
        sum_vl_lut_ = vl_lut * static_cast<float>(table_length_ / 16);
    }
    Lut& operator=(Lut&& other) noexcept {
        lut_ = std::move(other.lut_);
        delta_ = other.delta_;
        sum_vl_lut_ = other.sum_vl_lut_;
        max_sum_ = other.max_sum_;
        return *this;
    }

    [[nodiscard]] const uint8_t* lut() const { return lut_.data(); };
    [[nodiscard]] T delta() const { return delta_; };
    [[nodiscard]] T sum_vl() const { return sum_vl_lut_; };
    // delta() * max_sum() + sum_vl(): the largest estimate any code reaches (the scan's score bound).
    [[nodiscard]] uint32_t max_sum() const { return max_sum_; };

  private:
    template <class Q>
    uint32_t table_max_sum(const Q* q) const {
        uint32_t sum = 0;
        for (size_t t = 0; t < table_length_; t += 16) {
            Q best = 0;
            for (size_t e = 0; e < 16; ++e) best = std::max(best, q[t + e]);
            sum += best;
        }
        return sum;
    }
};
}  // namespace mars::rabitq