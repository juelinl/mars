#pragma once
// Which compute kernels exist, by operation and instruction set, whether this CPU runs them, and
// which one a configuration selects. Implementations live in kernels/<op>/<op>_<isa>.{hpp,cpp};
// each operation has a scalar reference the tests compare the others against.
#include <string>
#include <vector>
#include "kernels/plan.hpp"

namespace mars::kernels {
struct implementation {
    // refine_1bit | rerank | nearest | ivf_scan | reduce | fastscan | unpack_signs
    const char* operation;
    const char* name;  // the name a setting selects it by (e.g. MARS_RERANK_KERNEL=vnni)
    const char* isa;   // avx512 | avx512-vnni | amx-int8 | avx512-bf16 | amx-bf16 | scalar
    const char* file;  // relative to cpp/kernels/
    bool reference;    // the operation's scalar reference (tests only)
    bool available;    // this CPU runs it
};

// Every implementation, grouped by operation.
std::vector<implementation> implementations();
// One line: the planned implementation of each serving operation, its query bits, and what else
// this CPU could run, e.g. "refine_1bit=lut(avx512) q8 rerank=blocked(avx512)
// [available: refine_1bit lut,amx rerank blocked,pairwise,vnni,amx,amx8]".
std::string describe_selection(const kernel_plan& plan);
}  // namespace mars::kernels
