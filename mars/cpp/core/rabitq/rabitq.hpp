// Derived from RaBitQ-Library (https://github.com/VectorDB-NTU/RaBitQ-Library, commit 3f23aef; Apache License 2.0,
// see LICENSE in this directory). Modified by the MARS authors: NOTICE.md lists the changes.

#pragma once

#include <cmath>
#include <cstddef>
#include <vector>

#include "core/rabitq/defines.hpp"
#include "core/rabitq/data_layout.hpp"
#include "core/rabitq/rabitq_impl.hpp"

namespace mars::rabitq::quant {

struct RabitqConfig {
    double t_const = -1;
    explicit RabitqConfig() = default;
    RabitqConfig(RabitqConfig const&) = default;
    RabitqConfig(RabitqConfig&&) = default;
    RabitqConfig& operator=(const RabitqConfig&) = default;
    RabitqConfig& operator=(RabitqConfig&&) = default;
};

template <typename T>
inline void quantize_compact_ex_bits(const T* data, const T* centroid, size_t padded_dim, size_t ex_bits, char* ex_data,
                                     MetricType metric_type = METRIC_L2, RabitqConfig config = RabitqConfig()) {
    ExDataMap<T> cur_ex_data(ex_data, padded_dim, ex_bits);

    // we do not use this error factor here
    T ex_error;

    rabitq_impl::ex_bits::ex_bits_compact_code(data, centroid, padded_dim, ex_bits, cur_ex_data.ex_code(),
                                               cur_ex_data.f_add_ex(), cur_ex_data.f_rescale_ex(), ex_error,
                                               metric_type, config.t_const);
}

template <typename T, typename TP>
inline void quantize_scalar(const T* data, size_t dim, size_t total_bits, TP* total_code, T& delta, T& vl,
                            RabitqConfig config = RabitqConfig(),
                            ScalarQuantizerType scalar_quantizer_type = ScalarQuantizerType::RECONSTRUCTION) {
    std::vector<T> centroid(dim, 0);
    rabitq_impl::total_bits::rabitq_scalar_impl<T, TP>(data, centroid.data(), dim, total_bits, total_code, delta, vl,
                                                       config.t_const, scalar_quantizer_type);
}

}  // namespace mars::rabitq::quant
