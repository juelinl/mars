#pragma once
// The library's version and the export marker of its public symbols.

// Public functions and classes; everything else in libmars is hidden.
#define MARS_API __attribute__((visibility("default")))

namespace mars {
// The public API's version: the major number changes when a change breaks callers.
inline constexpr int kVersionMajor = 0;
inline constexpr int kVersionMinor = 1;

// The version string, e.g. "0.1".
MARS_API const char* version();
}  // namespace mars
