#include "kernels/plan.hpp"
#include <stdexcept>

namespace mars::kernels {
const char* refine_kernel_name(refine_kernel kernel) {
    return kernel == refine_kernel::kAmx ? "amx" : kernel == refine_kernel::kVnni ? "vnni" : "lut";
}

kernel_plan plan_kernels(const kernel_request& request) {
    using kernels::residual_kernel;
    kernel_plan plan;
    const bool amx = kernels::residual_amx_available();
    const bool vnni = kernels::residual_vnni_available();
    if (request.refine == "amx") {
        if (!amx)
            throw std::invalid_argument("refine kernel amx: AMX-INT8 is not available on this CPU");
        plan.refine = refine_kernel::kAmx;
    } else if (request.refine == "vnni") {
        if (!vnni)
            throw std::invalid_argument(
                "refine kernel vnni: AVX-512 VNNI is not available on this CPU");
        plan.refine = refine_kernel::kVnni;
    } else if (request.refine == "auto") {
        // AMX, else VNNI: the same int8 query and scores (and on a VNNI CPU without AMX 16-25%
        // faster than the tables), else FastScan tables of the query.
        plan.refine = amx    ? refine_kernel::kAmx
                      : vnni ? refine_kernel::kVnni
                             : refine_kernel::kFastScan;
    } else if (request.refine != "lut") {
        throw std::invalid_argument("refine kernel must be lut, amx, vnni or auto: " +
                                    request.refine);
    }
    const residual_kernel asked = kernels::parse_residual_kernel(request.rerank);
    if (asked == residual_kernel::kAmx8)
        throw std::invalid_argument("rerank kernel amx8 is chosen by the hybrid's high-plane pass");
    plan.rerank = kernels::resolve(asked);
    if (plan.rerank == residual_kernel::kAmx && !amx)
        throw std::invalid_argument("rerank kernel amx: AMX-INT8 is not available on this CPU");
    if (plan.rerank == residual_kernel::kVnni && !vnni)
        throw std::invalid_argument(
            "rerank kernel vnni: AVX-512 VNNI is not available on this CPU");
    return plan;
}
}  // namespace mars::kernels
