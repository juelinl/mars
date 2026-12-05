// Derived from RaBitQ-Library (https://github.com/VectorDB-NTU/RaBitQ-Library, commit 3f23aef; Apache License 2.0,
// see LICENSE in this directory). Modified by the MARS authors: NOTICE.md lists the changes.

#pragma once

#include <cstddef>
#include <type_traits>

namespace mars::rabitq {
template <typename T>
inline void assert_integral() {
    static_assert(std::is_integral_v<T>, "Template type T must be an integral type (int, long, unsigned, etc.).");
}

constexpr size_t div_round_up(size_t val, size_t div) { return (val / div) + static_cast<size_t>((val % div) != 0); }

constexpr size_t round_up_to_multiple(size_t val, size_t multiple_of) {
    return multiple_of * (div_round_up(val, multiple_of));
}

inline size_t floor_log2(size_t x) {
    size_t ret = 0;
    while (x > 1) {
        ret++;
        x >>= 1;
    }
    return ret;
}

}  // namespace mars::rabitq