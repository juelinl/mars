// The SIMD Chamfer scorers of the placement kNN graph (knn_kernels.hpp). This file is compiled
// with AMX-INT8 and AVX512-VPOPCNTDQ (CMakeLists.txt), so make a scorer only after the matching
// availability check.
#include "construction/knn_kernels.hpp"
#include <immintrin.h>
#include <algorithm>
#include <limits>
#include <vector>
#include "kernels/chamfer/chamfer.hpp"
#include "kernels/rerank/residual.hpp"

namespace mars::construction::knn_detail {
namespace {
using namespace mars::kernels::chamfer;

class simd_scorer final : public pair_scorer {
public:
    simd_scorer(const corpus& c, bool amx, size_t max_padded)
        : corpus_(c), amx_(amx), xbuf_(max_padded), ybuf_(max_padded) {}

    void anchor(size_t x) override {
        if (amx_)
            build_one_bit_amx_anchor(corpus_, x, anchor_);
    }

    float score(size_t x, size_t y) override {
        return amx_ ? chamfer_one_bit_amx(corpus_, x, anchor_, y, xbuf_.data(), ybuf_.data())
                    : chamfer_one_bit_avx512(corpus_, x, y, xbuf_.data(), ybuf_.data());
    }

private:
    const corpus& corpus_;
    bool amx_;
    one_bit_amx_anchor anchor_;
    std::vector<float> xbuf_, ybuf_;
};

}  // namespace

bool kernel_available(chamfer_kernel k) {
    if (k == chamfer_kernel::kAmx)
        return mars::kernels::residual_amx_available();
    if (k == chamfer_kernel::kAvx512)
        return __builtin_cpu_supports("avx512vpopcntdq");
    if (k == chamfer_kernel::kLut)
        return lut_kernel_available();
    return true;
}

std::unique_ptr<pair_scorer> make_simd_scorer(const corpus& c, bool amx, size_t max_padded) {
    return std::make_unique<simd_scorer>(c, amx, max_padded);
}

}  // namespace mars::construction::knn_detail
