// Derived from RaBitQ-Library (https://github.com/VectorDB-NTU/RaBitQ-Library, commit 3f23aef; Apache License 2.0,
// see LICENSE in this directory). Modified by the MARS authors: NOTICE.md lists the changes.
//
// The rotator interface alone, without the implementations (rotator.hpp) and their Eigen and
// SIMD headers: headers that only hold or pass a rotator include this one, so most of the engine
// compiles without Eigen.

#pragma once

#include <cstddef>
#include <cstdint>
#include <fstream>

namespace mars::rabitq {

enum class RotatorType : uint8_t { MatrixRotator, FhtKacRotator };

// abstract rotator
template <typename T>
class Rotator {
  protected:
    size_t dim_;
    size_t padded_dim_;
    bool has_seed_ = false;
    uint64_t seed_ = 0;

  public:
    explicit Rotator() = default;
    explicit Rotator(size_t dim, size_t padded_dim) : dim_(dim), padded_dim_(padded_dim){};
    virtual ~Rotator() = default;
    virtual void rotate(const T* src, T* dst) const = 0;
    virtual void load(std::ifstream&) = 0;
    virtual void save(std::ofstream&) const = 0;
    [[nodiscard]] size_t size() const { return this->padded_dim_; }
    [[nodiscard]] size_t dim() const { return this->dim_; }
    [[nodiscard]] size_t padded_dim() const { return this->padded_dim_; }
    [[nodiscard]] bool has_seed() const { return this->has_seed_; }
    [[nodiscard]] uint64_t seed() const { return this->seed_; }
};

}  // namespace mars::rabitq
