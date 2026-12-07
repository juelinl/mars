#pragma once
// The exceptions MARS throws. Every public function throws mars::error or one of its subclasses
// (and std::bad_alloc when memory runs out).
#include <stdexcept>
#include <string>
#include "mars/version.hpp"

namespace mars {
class MARS_API error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// A bad argument or setting: a wrong shape, a value out of range, a recall target with no tuned
// setting.
class MARS_API invalid_argument_error : public error {
public:
    using error::error;
};

// Something this machine or this library version cannot do: a CPU without AVX-512, an index
// written by another version.
class MARS_API unsupported_error : public error {
public:
    using error::error;
};

// A file that cannot be opened, read or written.
class MARS_API io_error : public error {
public:
    using error::error;
};
}  // namespace mars
