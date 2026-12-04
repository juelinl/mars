#pragma once
// Per-thread document-pair scorers for the placement kNN graph (knn_graph.cpp): the 1-bit Chamfer
// of an anchor document x against candidate documents y (kernels/chamfer/chamfer.hpp). Each
// instruction set is confined to one file, so nothing runs on a CPU without it: the AMX and AVX-512
// scorers live in knn_kernels.cpp, the AVX-512BW lookup-table scorer in knn_lut.cpp, the portable
// scalar scorer in knn_graph.cpp. All 1-bit scorers give the same scores bit for bit.
#include <cstddef>
#include <memory>
#include <string>
#include "kernels/chamfer/corpus.hpp"

namespace mars::construction::knn_detail {
// The 1-bit Chamfer back ends: AMX-INT8, AVX-512 popcount, AVX-512BW lookup tables, scalar.
enum class chamfer_kernel {
    amx,
    avx512,
    lut,
    portable
};
const char* kernel_name(chamfer_kernel);  // amx-int8, avx512-popcount, avx512-lut, portable
bool kernel_available(chamfer_kernel);
// amx (AMX-INT8), else avx512 (AVX512-VPOPCNTDQ), else lut (AVX-512BW), else portable.
chamfer_kernel best_kernel();
// auto | amx | avx512 | lut | portable.
chamfer_kernel kernel_named(const std::string& name);

// One thread's scorer, not thread safe. anchor(x) prepares document x once; score and exact then
// take that same x against any number of candidates y.
class pair_scorer {
public:
    virtual ~pair_scorer() = default;
    virtual void anchor(size_t x) = 0;
    // The graph's similarity: without the per-token factors when the scorer was made with
    // constant_factor, else the same as exact.
    virtual float score(size_t x, size_t y) = 0;
    virtual float exact(size_t x, size_t y) = 0;  // the factor-scaled 1-bit Chamfer
};

// The 1-bit scorer for `kernel`. max_padded: the longest document's token count padded to 16, plus
// 16, which sizes each scorer's scratch.
std::unique_ptr<pair_scorer> make_scorer(const kernels::chamfer::corpus& c,
                                         chamfer_kernel kernel,
                                         bool constant_factor,
                                         size_t max_padded);
// The lookup-table scorer (knn_lut.cpp), which needs transpose_codes(c) first, and its CPU check
// (AVX-512BW).
std::unique_ptr<pair_scorer> make_lut_scorer(const kernels::chamfer::corpus& c,
                                             bool constant_factor,
                                             size_t max_padded);
bool lut_kernel_available();
// Fills c.tb from c.lo and c.hi: each document's code bytes transposed, so that byte j of all its
// padded tokens is contiguous.
void transpose_codes(kernels::chamfer::corpus& c);
// The AMX-INT8 (amx) or AVX-512 popcount scorer (knn_kernels.cpp).
std::unique_ptr<pair_scorer> make_simd_scorer(const kernels::chamfer::corpus& c,
                                              bool amx,
                                              bool constant_factor,
                                              size_t max_padded);
// The bf16 Chamfer of the float tokens (c.bf16) on AMX-BF16, the reference of the graph's recall
// check: score(x, y) after anchor(x).
std::unique_ptr<pair_scorer> make_bf16_scorer(const kernels::chamfer::corpus& c, size_t max_padded);
bool bf16_scorer_available();
// The full-precision symmetric Chamfer of the unit float32 tokens (c.f32, padded rows zero):
// 1/2 (mean_x max_y <x, y> + mean_y max_x <x, y>), with AVX-512 FMAs on 4 x 4 token blocks. score
// and exact are the same and anchor does nothing. An empty document scores -infinity.
std::unique_ptr<pair_scorer> make_fp32_scorer(const kernels::chamfer::corpus& c, size_t max_padded);
}  // namespace mars::construction::knn_detail
