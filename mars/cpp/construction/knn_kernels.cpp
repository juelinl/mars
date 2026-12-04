// The SIMD Chamfer scorers of the placement kNN graph (knn_kernels.hpp). This file is compiled
// with AMX-INT8, AMX-BF16, AVX512-BF16 and AVX512-VPOPCNTDQ (CMakeLists.txt), so make a scorer only
// after the matching availability check.
#include "construction/knn_kernels.hpp"
#include <immintrin.h>
#include <algorithm>
#include <limits>
#include <vector>
#include "kernels/chamfer/chamfer.hpp"
#include "kernels/gemm/nearest.hpp"
#include "kernels/rerank/residual.hpp"

namespace mars::construction::knn_detail {
namespace {
using namespace mars::kernels::chamfer;

class simd_scorer final : public pair_scorer {
public:
    simd_scorer(const corpus& c, bool amx, bool constant_factor, size_t max_padded)
        : c_(c), amx_(amx), constant_(constant_factor), xbuf_(max_padded), ybuf_(max_padded) {}

    void anchor(size_t x) override {
        if (amx_)
            build_one_bit_amx_anchor(c_, x, anchor_);
    }

    float score(size_t x, size_t y) override {
        if (constant_)
            return amx_
                       ? chamfer_one_bit_amx_nofactor(c_, x, anchor_, y, xbuf_.data(), ybuf_.data())
                       : chamfer_one_bit_avx512_nofactor(c_, x, y, xbuf_.data(), ybuf_.data());
        return exact(x, y);
    }

    float exact(size_t x, size_t y) override {
        return amx_ ? chamfer_one_bit_amx(c_, x, anchor_, y, xbuf_.data(), ybuf_.data())
                    : chamfer_one_bit_avx512(c_, x, y, xbuf_.data(), ybuf_.data());
    }

private:
    const corpus& c_;
    bool amx_, constant_;
    one_bit_amx_anchor anchor_;
    std::vector<float> xbuf_, ybuf_;
};

class bf16_scorer final : public pair_scorer {
public:
    bf16_scorer(const corpus& c, size_t max_padded) : c_(c), xbuf_(max_padded), ybuf_(max_padded) {}

    void anchor(size_t x) override { build_bf16_amx_anchor(c_, x, anchor_); }

    float score(size_t x, size_t y) override {
        return chamfer_bf16_amx(c_, x, anchor_, y, xbuf_.data(), ybuf_.data());
    }

    float exact(size_t x, size_t y) override { return score(x, y); }

private:
    const corpus& c_;
    bf16_amx_anchor anchor_;
    std::vector<float> xbuf_, ybuf_;
};

class fp32_scorer final : public pair_scorer {
public:
    fp32_scorer(const corpus& c, size_t max_padded) : c_(c), rows_(max_padded), cols_(max_padded) {}

    void anchor(size_t) override {}

    float exact(size_t x, size_t y) override { return score(x, y); }

    float score(size_t x, size_t y) override {
        const size_t nx = c_.len[x], ny = c_.len[y];
        if (!nx || !ny)
            return -std::numeric_limits<float>::infinity();
        const float* X = c_.f32.data() + c_.start[x] * D;
        const float* Y = c_.f32.data() + c_.start[y] * D;
        std::fill(rows_.begin(), rows_.begin() + nx, -std::numeric_limits<float>::infinity());
        std::fill(cols_.begin(), cols_.begin() + ny, -std::numeric_limits<float>::infinity());
        // Blocks may run past nx or ny up to the next multiple of 4. Those rows are the document's
        // zero padding (rows are padded to 16), and their dot products are skipped below.
        for (size_t i = 0; i < nx; i += 4)
            for (size_t j = 0; j < ny; j += 4) {
                // A 4 x 4 block of token pairs. acc[a][b] holds 16 lanes of partial sums for X
                // row i + a and Y row j + b, lane l summing dimensions l, l + 16, ... Each row is
                // loaded once per 16 dimensions and used 4 times. The lane sum is the dot product.
                __m512 acc[4][4];
                for (auto& row : acc)
                    for (auto& a : row)
                        a = _mm512_setzero_ps();
                for (size_t d = 0; d < D; d += 16) {
                    __m512 xv[4], yv[4];
                    for (int a = 0; a < 4; ++a)
                        xv[a] = _mm512_loadu_ps(X + (i + a) * D + d);
                    for (int b = 0; b < 4; ++b)
                        yv[b] = _mm512_loadu_ps(Y + (j + b) * D + d);
                    for (int a = 0; a < 4; ++a)
                        for (int b = 0; b < 4; ++b)
                            acc[a][b] = _mm512_fmadd_ps(xv[a], yv[b], acc[a][b]);
                }
                for (size_t a = 0; a < 4 && i + a < nx; ++a)
                    for (size_t b = 0; b < 4 && j + b < ny; ++b) {
                        const float s = _mm512_reduce_add_ps(acc[a][b]);
                        rows_[i + a] = std::max(rows_[i + a], s);
                        cols_[j + b] = std::max(cols_[j + b], s);
                    }
            }
        double rx = 0, cy = 0;
        for (size_t i = 0; i < nx; ++i)
            rx += rows_[i];
        for (size_t j = 0; j < ny; ++j)
            cy += cols_[j];
        return float(0.5 * (rx / double(nx) + cy / double(ny)));
    }

private:
    const corpus& c_;
    std::vector<float> rows_, cols_;
};
}  // namespace

std::unique_ptr<pair_scorer> make_fp32_scorer(const corpus& c, size_t max_padded) {
    return std::make_unique<fp32_scorer>(c, max_padded);
}

bool kernel_available(chamfer_kernel k) {
    if (k == chamfer_kernel::amx)
        return mars::kernels::residual_amx_available();
    if (k == chamfer_kernel::avx512)
        return __builtin_cpu_supports("avx512vpopcntdq");
    if (k == chamfer_kernel::lut)
        return lut_kernel_available();
    return true;
}

bool bf16_scorer_available() {
    return mars::kernels::nearest::amx_available();
}

std::unique_ptr<pair_scorer> make_simd_scorer(const corpus& c,
                                              bool amx,
                                              bool constant_factor,
                                              size_t max_padded) {
    return std::make_unique<simd_scorer>(c, amx, constant_factor, max_padded);
}

std::unique_ptr<pair_scorer> make_bf16_scorer(const corpus& c, size_t max_padded) {
    return std::make_unique<bf16_scorer>(c, max_padded);
}
}  // namespace mars::construction::knn_detail
