#pragma once
// The serving kernels a search runs, chosen once at startup: the requested names (settings and
// command line, with "auto") resolved against this CPU, so the stages receive typed choices and
// never parse names or probe the CPU. An explicit request this CPU cannot run fails here, before
// any query.
#include <cstddef>
#include <string>
#include "kernels/rerank/residual.hpp"

namespace mars::kernels {
// One-bit refinement kernels: FastScan lookup tables (AVX-512), AMX-INT8 tiles, or AVX-512 VNNI,
// which reproduces the AMX kernel's integer sums and scores bit for bit (refine/one_bit_vnni.hpp).
// rabitq_lut: RaBitQ-Library v0.7.0's default 8-bit FastScan tables (core/rabitq/v070.hpp),
// scored as fastscan.
enum class refine_kernel {
    fastscan,
    amx,
    vnni,
    rabitq_lut
};
// The setting's name: lut | amx | vnni | rabitq-lut.
const char* refine_kernel_name(refine_kernel kernel);

struct kernel_plan {
    refine_kernel refine = refine_kernel::fastscan;
    // 8 or 16; the lut kernel also takes 4 (4-bit query levels) and 1 (sign matches only).
    size_t refine_query_bits = 8;
    // Resolved, never automatic.
    kernels::residual_kernel rerank = kernels::residual_kernel::blocked;

    // Query bits of the integer rerank layout: 16, or 8 for amx8; 0 for the float and scalar
    // kernels.
    size_t rerank_query_bits() const { return kernels::residual_query_bits(rerank); }
};

struct kernel_request {
    // lut | rabitq-lut | amx | vnni | auto. auto picks amx where available, else lut: vnni runs
    // only on request, so a CPU without AMX keeps the table kernel's scores.
    std::string refine = "lut";
    size_t refine_query_bits = 8;
    // blocked | pairwise | rabitq | vnni | amx | scalar | auto (amx, else vnni, else blocked)
    std::string rerank = "blocked";
    size_t rerank_query_bits = 16;  // 16, or 8 for an int8 query (AMX rerank only: amx8)
};

// Resolves a request against this CPU; throws std::invalid_argument for a kernel this CPU cannot
// run or an unsupported combination of kernel and query bits.
kernel_plan plan_kernels(const kernel_request& request);
}  // namespace mars::kernels
