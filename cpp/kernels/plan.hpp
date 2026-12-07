#pragma once
// The serving kernels a search runs, chosen once at startup: the requested names (settings and
// command line, with "auto") resolved against this CPU, so the stages receive typed choices and
// never parse names or probe the CPU. An explicit request this CPU cannot run fails here, before
// any query.
#include <cstddef>
#include <string>
#include "kernels/rerank/residual.hpp"

namespace mars::kernels {
// One-bit refinement kernels, by CPU: AMX-INT8 tiles, else AVX-512 VNNI (the AMX kernel's int8
// query, integer sums and scores bit for bit; refine/one_bit_vnni.hpp), else AVX-512 BW (the same
// again, each VNNI product as two instructions; refine/one_bit_avx512bw.hpp). FastScan lookup
// tables of the query (lut: another quantization, so slightly different scores) remain on
// request. The query is 8-bit: the refinement only picks the shortlist, and a finer query leaves
// recall unchanged.
enum class refine_kernel {
    kFastScan,
    kAmx,
    kVnni,
    kAvx512bw
};
// The setting's name: lut | amx | vnni | avx512bw.
const char* refine_kernel_name(refine_kernel kernel);

struct kernel_plan {
    refine_kernel refine = refine_kernel::kFastScan;
    static constexpr size_t kRefineQueryBits = 8;
    // Resolved, never automatic: amx, vnni, blocked (AVX-512) or scalar. The hybrid's high-plane
    // pass may use amx8 (an int8 query) on its own (searcher.cpp).
    kernels::residual_kernel rerank = kernels::residual_kernel::kBlocked;

    // Query bits of the integer rerank layout: 16 (vnni, amx), 8 for amx8; 0 for the float and
    // scalar kernels.
    size_t rerank_query_bits() const { return kernels::residual_query_bits(rerank); }
};

struct kernel_request {
    std::string refine = "lut";      // lut | amx | vnni | avx512bw | auto (amx, vnni, avx512bw)
    std::string rerank = "blocked";  // blocked | vnni | amx | scalar | auto (amx, vnni, blocked)
};

// Resolves a request against this CPU; throws std::invalid_argument for a kernel this CPU cannot
// run.
kernel_plan plan_kernels(const kernel_request& request);
}  // namespace mars::kernels
