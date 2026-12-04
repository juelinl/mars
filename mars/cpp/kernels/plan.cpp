#include "kernels/plan.hpp"
#include <stdexcept>

namespace mars::kernels {
const char* refine_kernel_name(refine_kernel kernel) {
    return kernel == refine_kernel::amx          ? "amx"
           : kernel == refine_kernel::vnni       ? "vnni"
           : kernel == refine_kernel::rabitq_lut ? "rabitq-lut"
                                                 : "lut";
}

kernel_plan plan_kernels(const kernel_request& request) {
    using kernels::residual_kernel;
    kernel_plan plan;
    const bool amx = kernels::residual_amx_available();
    if (request.refine == "amx") {
        if (!amx)
            throw std::invalid_argument("refine kernel amx: AMX-INT8 is not available on this CPU");
        plan.refine = refine_kernel::amx;
    } else if (request.refine == "vnni") {
        if (!kernels::residual_vnni_available())
            throw std::invalid_argument(
                "refine kernel vnni: AVX-512 VNNI is not available on this CPU");
        plan.refine = refine_kernel::vnni;
    } else if (request.refine == "auto") {
        plan.refine = amx ? refine_kernel::amx : refine_kernel::fastscan;
    } else if (request.refine == "rabitq-lut") {
        if (request.refine_query_bits != 8)
            throw std::invalid_argument(
                "refine kernel rabitq-lut is RaBitQ-Library's 8-bit table: refine query bits 8");
        plan.refine = refine_kernel::rabitq_lut;
    } else if (request.refine != "lut") {
        throw std::invalid_argument("refine kernel must be lut, rabitq-lut, amx, vnni or auto: " +
                                    request.refine);
    }
    if (request.refine_query_bits != 8 && request.refine_query_bits != 16)
        throw std::invalid_argument("refine query bits must be 8 or 16");
    plan.refine_query_bits = request.refine_query_bits;

    const residual_kernel asked = kernels::parse_residual_kernel(request.rerank);
    if (asked == residual_kernel::amx8)
        throw std::invalid_argument("rerank kernel amx8: request amx with rerank query bits 8");
    plan.rerank = kernels::resolve(asked);
    if (plan.rerank == residual_kernel::amx && !amx)
        throw std::invalid_argument("rerank kernel amx: AMX-INT8 is not available on this CPU");
    if (plan.rerank == residual_kernel::vnni && !kernels::residual_vnni_available())
        throw std::invalid_argument(
            "rerank kernel vnni: AVX-512 VNNI is not available on this CPU");
    if (request.rerank_query_bits == 8) {
        if (plan.rerank != residual_kernel::amx)
            throw std::invalid_argument(
                std::string("rerank query bits 8 needs the AMX rerank, not ") +
                kernels::residual_kernel_name(plan.rerank));
        plan.rerank = residual_kernel::amx8;
    } else if (request.rerank_query_bits != 16) {
        throw std::invalid_argument("rerank query bits must be 8 or 16");
    }
    return plan;
}
}  // namespace mars::kernels
