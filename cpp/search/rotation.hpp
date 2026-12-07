#pragma once
// The random rotation every token and query goes through before quantization (RaBitQ's FHT-Kac
// rotator). A bundle stores it in rotation.bin after the index's dimensions and counts.
#include <cstddef>
#include <memory>
#include <string>
#include "core/rabitq/rotator_base.hpp"
#include "search/corpus_shape.hpp"

namespace mars {
class rotation {
public:
    explicit rotation(std::unique_ptr<rabitq::Rotator<float>> rotator);
    rotation(rotation&&) noexcept;
    rotation& operator=(rotation&&) noexcept;
    ~rotation();

    // Rotates one dim-float row into padded_dim floats.
    void rotate(const float* row, float* rotated) const { rotator_->rotate(row, rotated); }

    size_t dim() const { return rotator_->dim(); }

    size_t padded_dim() const { return rotator_->size(); }

    const rabitq::Rotator<float>& rotator() const { return *rotator_; }

private:
    std::unique_ptr<rabitq::Rotator<float>> rotator_;
};

// A bundle's rotation.bin: the index's dimensions and counts (`shape`, without document offsets),
// the extended-code bits its query objects use, and the rotation.
struct rotation_file {
    corpus_shape shape;
    size_t query_ex_bits = 0;
    mars::rotation rotation;
};
rotation_file load_rotation_file(const std::string& path);
}  // namespace mars
