// The rerank kernel choice: names, the automatic pick, and dispatch to the implementations
// (residual_fp32_avx512.cpp, residual_int16_vnni.cpp, residual_int8_amx.cpp,
// residual_fp64_scalar.cpp).
#include "kernels/rerank/residual.hpp"
#include <atomic>
#include <stdexcept>
#include <string>

namespace mars::kernels {
namespace {
std::atomic<int> amx_schedule_choice{int(amx_schedule::kOptimized)};
}

void set_amx_schedule(amx_schedule schedule) {
    amx_schedule_choice.store(int(schedule));
}

amx_schedule current_amx_schedule() {
    return amx_schedule(amx_schedule_choice.load(std::memory_order_relaxed));
}

const char* residual_kernel_name(residual_kernel kernel) {
    switch (kernel) {
        case residual_kernel::kBlocked:
            return "blocked";
        case residual_kernel::kVnni:
            return "vnni";
        case residual_kernel::kAmx:
            return "amx";
        case residual_kernel::kAmx8:
            return "amx8";
        case residual_kernel::kScalar:
            return "scalar";
        case residual_kernel::kAutomatic:
            return "auto";
    }
    return "?";
}

residual_kernel resolve(residual_kernel kernel) {
    if (kernel != residual_kernel::kAutomatic)
        return kernel;
    static const residual_kernel best = residual_amx_available()    ? residual_kernel::kAmx
                                        : residual_vnni_available() ? residual_kernel::kVnni
                                                                    : residual_kernel::kBlocked;
    return best;
}

residual_kernel parse_residual_kernel(const std::string& name) {
    if (name == "blocked")
        return residual_kernel::kBlocked;
    if (name == "vnni")
        return residual_kernel::kVnni;
    if (name == "amx")
        return residual_kernel::kAmx;
    if (name == "amx8")
        return residual_kernel::kAmx8;
    if (name == "scalar")
        return residual_kernel::kScalar;
    if (name == "auto")
        return residual_kernel::kAutomatic;
    throw std::invalid_argument("rerank kernel must be blocked, vnni, amx, amx8, scalar or auto: " +
                                name);
}

size_t residual_query_bits(residual_kernel kernel) {
    switch (resolve(kernel)) {
        case residual_kernel::kVnni:
        case residual_kernel::kAmx:
            return 16;
        case residual_kernel::kAmx8:
            return 8;
        default:
            return 0;
    }
}

bool residual_has_argmax(residual_kernel kernel) {
    switch (resolve(kernel)) {
        case residual_kernel::kBlocked:
        case residual_kernel::kVnni:
        case residual_kernel::kAmx:
        case residual_kernel::kAmx8:
            return true;
        default:
            return false;
    }
}

float residual_maxsim_argmax(const residual_document& doc,
                             const query_object* queries,
                             size_t num_query_tokens,
                             residual_kernel kernel,
                             const residual_int::query_layout* prepared,
                             int32_t* winner) {
    switch (resolve(kernel)) {
        case residual_kernel::kBlocked:
            return residual_maxsim_argmax_blocked(doc, queries, num_query_tokens, winner);
        case residual_kernel::kVnni:
            return residual_maxsim_argmax_vnni(doc, queries, num_query_tokens, prepared, winner);
        case residual_kernel::kAmx:
            return residual_maxsim_argmax_amx(doc, queries, num_query_tokens, 16, prepared, winner);
        case residual_kernel::kAmx8:
            return residual_maxsim_argmax_amx(doc, queries, num_query_tokens, 8, prepared, winner);
        default:
            throw std::invalid_argument(
                "no argmax form of this rerank kernel (blocked, vnni, amx, amx8)");
    }
}

float residual_maxsim(const residual_document& doc,
                      const query_object* queries,
                      size_t num_query_tokens,
                      residual_kernel kernel,
                      const residual_int::query_layout* prepared) {
    switch (kernel) {
        case residual_kernel::kBlocked:
            return residual_maxsim_blocked(doc, queries, num_query_tokens);
        case residual_kernel::kVnni:
            return residual_maxsim_vnni(doc, queries, num_query_tokens, prepared);
        case residual_kernel::kAmx:
            return residual_maxsim_amx(doc, queries, num_query_tokens, 16, prepared);
        case residual_kernel::kAmx8:
            return residual_maxsim_amx(doc, queries, num_query_tokens, 8, prepared);
        case residual_kernel::kScalar:
            return residual_maxsim_scalar(doc, queries, num_query_tokens);
        case residual_kernel::kAutomatic:
            break;
    }
    return residual_maxsim(
        doc, queries, num_query_tokens, resolve(residual_kernel::kAutomatic), prepared);
}

}  // namespace mars::kernels
