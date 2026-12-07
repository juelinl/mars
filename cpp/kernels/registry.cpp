#include "kernels/registry.hpp"
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <iterator>
#include <string>
#include <vector>
#include "kernels/gemm/nearest.hpp"
#include "kernels/rerank/residual.hpp"

namespace mars::kernels {
using namespace fmt::literals;

std::vector<implementation> implementations() {
    const bool vnni = kernels::residual_vnni_available(),
               amx_int8 = kernels::residual_amx_available();
    const bool bf16 = nearest::avx512_bf16_available(), amx_bf16 = nearest::amx_available();
    return {
        {"refine_1bit", "lut", "avx512", "refine/one_bit_avx512.hpp", false, true},
        {"refine_1bit", "avx512bw", "avx512", "refine/one_bit_avx512bw.cpp", false, true},
        {"refine_1bit", "amx", "amx-int8", "refine/one_bit_amx.cpp", false, amx_int8},
        {"refine_1bit", "vnni", "avx512-vnni", "refine/one_bit_vnni.cpp", false, vnni},
        {"refine_1bit", "scalar", "scalar", "refine/one_bit_scalar.hpp", true, true},
        {"rerank", "blocked", "avx512", "rerank/residual_fp32_avx512.cpp", false, true},
        {"rerank", "vnni", "avx512-vnni", "rerank/residual_int16_vnni.cpp", false, vnni},
        {"rerank", "amx", "amx-int8", "rerank/residual_int8_amx.cpp", false, amx_int8},
        {"rerank",
         "amx8",
         "amx-int8",
         "rerank/residual_int8_amx.cpp (int8 query)",
         false,
         amx_int8},
        {"rerank", "scalar", "scalar", "rerank/residual_fp64_scalar.cpp", true, true},
        {"nearest", "fp32", "avx512", "gemm/nearest_avx512.cpp", false, true},
        {"nearest", "avx512-bf16", "avx512-bf16", "gemm/nearest_avx512bf16.cpp", false, bf16},
        {"nearest", "amx-bf16", "amx-bf16", "gemm/nearest_amx.cpp", false, amx_bf16},
        {"nearest",
         "scalar",
         "scalar",
         "../tests/nearest_test.cpp (double brute force)",
         true,
         true},
        {"ivf_scan",
         "signs-bits4",
         "avx512",
         "scan/leaf_tile_signs_avx512.hpp (4-bit query over sign codes, segmented maximum)",
         false,
         true},
        {"ivf_scan",
         "scalar",
         "scalar",
         "../tests/bits4_scan_test.cpp (scalar sums of the 4-bit query)",
         true,
         true},
        {"reduce",
         "fused",
         "avx512",
         "reduce/fused_update.hpp (one state per document)",
         false,
         true},
        {"reduce", "scalar", "scalar", "reduce/fused_update.hpp (fused_update_scalar)", true, true},
        {"fastscan", "hacc", "avx512", "fastscan/fastscan_avx512.hpp", false, true},
        {"fastscan",
         "scalar",
         "scalar",
         "refine/one_bit_scalar.hpp (lut16 table decode and sum)",
         true,
         true},
    };
}

std::string describe_selection(const kernel_plan& plan) {
    const auto all = implementations();
    auto isa_of = [&](const char* op, const std::string& name) -> std::string {
        for (const auto& i : all)
            if (i.operation == std::string(op) && i.name == name)
                return i.isa;
        return "?";
    };
    const std::string refine_name = refine_kernel_name(plan.refine);
    const std::string rerank_name = kernels::residual_kernel_name(plan.rerank);
    std::string out = fmt::format(
        "refine_1bit={refine}({refine_isa}) q{refine_bits} rerank={rerank}({rerank_isa})",
        "refine"_a = refine_name,
        "refine_isa"_a = isa_of("refine_1bit", refine_name),
        "refine_bits"_a = kernel_plan::kRefineQueryBits,
        "rerank"_a = rerank_name,
        "rerank_isa"_a = isa_of("rerank", rerank_name));
    if (plan.rerank_query_bits())
        fmt::format_to(std::back_inserter(out), " q{bits}", "bits"_a = plan.rerank_query_bits());
    out += " [available:";
    for (const char* op : {"refine_1bit", "rerank"}) {
        std::vector<std::string> names;
        for (const auto& i : all)
            if (i.operation == std::string(op) && i.available && !i.reference)
                names.push_back(i.name);
        fmt::format_to(std::back_inserter(out),
                       " {operation} {names}",
                       "operation"_a = op,
                       "names"_a = fmt::join(names, ","));
    }
    out += "]";
    return out;
}
}  // namespace mars::kernels
