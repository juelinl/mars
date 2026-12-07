// The CPU check of the public functions (api/guard.hpp). Compiled for baseline x86-64, so it runs
// on any CPU and can say what is missing instead of failing on an illegal instruction.
#include <string>
#include "api/guard.hpp"

namespace mars::api {
void require_cpu() {
    __builtin_cpu_init();
    std::string missing;
    auto need = [&](bool present, const char* name) {
        if (!present)
            missing += std::string(missing.empty() ? "" : ", ") + name;
    };
    need(__builtin_cpu_supports("avx512f"), "AVX-512 F");
    need(__builtin_cpu_supports("avx512bw"), "AVX-512 BW");
    need(__builtin_cpu_supports("avx512dq"), "AVX-512 DQ");
    need(__builtin_cpu_supports("avx512vl"), "AVX-512 VL");
    need(__builtin_cpu_supports("avx512cd"), "AVX-512 CD");
    if (!missing.empty())
        throw unsupported_error(
            "MARS needs a CPU with AVX-512 F, BW, DQ, VL and CD (Intel "
            "Skylake-SP or later, AMD Zen 4 or later); this one lacks " +
            missing);
}
}  // namespace mars::api
