// The rerank kernel choice: names, the automatic pick, and dispatch to the implementations
// (residual_fp32_avx512.cpp, residual_int16_vnni.cpp, residual_int8_amx.cpp,
// residual_fp64_scalar.cpp).
#include "kernels/rerank/residual.hpp"
#include <atomic>
#include <stdexcept>
#include <string>

namespace mars::kernels {
namespace {
std::atomic<int> amx_schedule_choice{int(amx_schedule::optimized)};
}

void set_amx_schedule(amx_schedule schedule) {
    amx_schedule_choice.store(int(schedule));
}

amx_schedule current_amx_schedule() {
    return amx_schedule(amx_schedule_choice.load(std::memory_order_relaxed));
}

amx_schedule parse_amx_schedule(const std::string& name) {
    if (name == "optimized")
        return amx_schedule::optimized;
    if (name == "decode-first")
        return amx_schedule::decode_first;
    if (name == "naive")
        return amx_schedule::naive;
    throw std::invalid_argument("AMX schedule must be optimized, decode-first or naive: " + name);
}

const char* amx_schedule_name(amx_schedule schedule) {
    return schedule == amx_schedule::naive          ? "naive"
           : schedule == amx_schedule::decode_first ? "decode-first"
                                                    : "optimized";
}

const char* residual_kernel_name(residual_kernel kernel) {
    switch (kernel) {
        case residual_kernel::blocked:
            return "blocked";
        case residual_kernel::pairwise:
            return "pairwise";
        case residual_kernel::rabitq:
            return "rabitq";
        case residual_kernel::vnni:
            return "vnni";
        case residual_kernel::amx:
            return "amx";
        case residual_kernel::amx8:
            return "amx8";
        case residual_kernel::scalar:
            return "scalar";
        case residual_kernel::automatic:
            return "auto";
    }
    return "?";
}

residual_kernel resolve(residual_kernel kernel) {
    if (kernel != residual_kernel::automatic)
        return kernel;
    static const residual_kernel best = residual_amx_available()    ? residual_kernel::amx
                                        : residual_vnni_available() ? residual_kernel::vnni
                                                                    : residual_kernel::blocked;
    return best;
}

residual_kernel parse_residual_kernel(const std::string& name) {
    if (name == "blocked")
        return residual_kernel::blocked;
    if (name == "pairwise")
        return residual_kernel::pairwise;
    if (name == "rabitq")
        return residual_kernel::rabitq;
    if (name == "vnni")
        return residual_kernel::vnni;
    if (name == "amx")
        return residual_kernel::amx;
    if (name == "amx8")
        return residual_kernel::amx8;
    if (name == "scalar")
        return residual_kernel::scalar;
    if (name == "auto")
        return residual_kernel::automatic;
    throw std::invalid_argument(
        "rerank kernel must be blocked, pairwise, rabitq, vnni, amx, amx8, scalar or auto: " +
        name);
}

size_t residual_query_bits(residual_kernel kernel) {
    switch (resolve(kernel)) {
        case residual_kernel::vnni:
        case residual_kernel::amx:
            return 16;
        case residual_kernel::amx8:
            return 8;
        default:
            return 0;
    }
}

bool residual_has_argmax(residual_kernel kernel) {
    switch (resolve(kernel)) {
        case residual_kernel::blocked:
        case residual_kernel::vnni:
        case residual_kernel::amx:
        case residual_kernel::amx8:
            return true;
        default:
            return false;
    }
}

float residual_maxsim_argmax(const residual_document& doc,
                             const query_object* queries,
                             size_t nq,
                             residual_kernel kernel,
                             const residual_int::query_layout* prepared,
                             int32_t* winner) {
    switch (resolve(kernel)) {
        case residual_kernel::blocked:
            return residual_maxsim_argmax_blocked(doc, queries, nq, winner);
        case residual_kernel::vnni:
            return residual_maxsim_argmax_vnni(doc, queries, nq, prepared, winner);
        case residual_kernel::amx:
            return residual_maxsim_argmax_amx(doc, queries, nq, 16, prepared, winner);
        case residual_kernel::amx8:
            return residual_maxsim_argmax_amx(doc, queries, nq, 8, prepared, winner);
        default:
            throw std::invalid_argument(
                "no argmax form of this rerank kernel (blocked, vnni, amx, amx8)");
    }
}

float residual_maxsim(const residual_document& doc,
                      const query_object* queries,
                      size_t nq,
                      residual_kernel kernel,
                      const residual_int::query_layout* prepared) {
    switch (kernel) {
        case residual_kernel::blocked:
            return residual_maxsim_blocked(doc, queries, nq);
        case residual_kernel::pairwise:
            return residual_maxsim_pairwise(doc, queries, nq);
        case residual_kernel::rabitq:
            return residual_maxsim_rabitq(doc, queries, nq);
        case residual_kernel::vnni:
            return residual_maxsim_vnni(doc, queries, nq, prepared);
        case residual_kernel::amx:
            return residual_maxsim_amx(doc, queries, nq, 16, prepared);
        case residual_kernel::amx8:
            return residual_maxsim_amx(doc, queries, nq, 8, prepared);
        case residual_kernel::scalar:
            return residual_maxsim_scalar(doc, queries, nq);
        case residual_kernel::automatic:
            break;
    }
    return residual_maxsim(doc, queries, nq, resolve(residual_kernel::automatic), prepared);
}

}  // namespace mars::kernels
