// kernels/registry.hpp. The registry must list exactly one available scalar reference per
// operation, and plan_kernels must resolve auto per CPU and reject unavailable or invalid
// requests.
#include <fmt/format.h>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/print.hpp"
#include "kernels/registry.hpp"
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

void check(bool x, const std::string& what) {
    if (!x)
        throw std::runtime_error(what);
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    std::map<std::string, int> references;
    for (const auto& i : kernels::implementations()) {
        references[i.operation] += i.reference;
        if (i.reference)
            check(i.available, std::string("reference unavailable: ") + i.operation);
    }
    for (const auto& [op, n] : references)
        check(n == 1, "operation without exactly one scalar reference: " + op);
    const auto line = kernels::describe_selection(kernels::plan_kernels({"lut", "blocked"}));
    check(line.find("refine_1bit=lut(avx512) q8 rerank=blocked(avx512) [") == 0,
          "selection line: " + line);
    // The plan resolves names once: auto picks per CPU; unavailable kernels and invalid names fail.
    auto fails = [](const kernels::kernel_request& r) {
        try {
            kernels::plan_kernels(r);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    const bool amx = kernels::residual_amx_available(), vnni = kernels::residual_vnni_available();
    const auto automatic = kernels::plan_kernels({"auto", "auto"});
    check(automatic.refine == (amx    ? kernels::refine_kernel::kAmx
                               : vnni ? kernels::refine_kernel::kVnni
                                      : kernels::refine_kernel::kFastScan) &&
              automatic.rerank == (amx    ? kernels::residual_kernel::kAmx
                                   : vnni ? kernels::residual_kernel::kVnni
                                          : kernels::residual_kernel::kBlocked),
          "auto plan");
    check(fails({"amx", "blocked"}) == !amx && fails({"lut", "amx"}) == !amx, "amx availability");
    check(fails({"vnni", "blocked"}) == !vnni && fails({"lut", "vnni"}) == !vnni,
          "vnni availability");
    if (vnni)
        check(kernels::plan_kernels({"vnni", "vnni"}).refine == kernels::refine_kernel::kVnni,
              "vnni plan");
    check(fails({"lut", "amx8"}) && fails({"rabitq-lut", "blocked"}) &&
              fails({"lut", "pairwise"}) && fails({"fast", "blocked"}),
          "invalid requests");
    check(line.find("scalar") == std::string::npos, "references are not listed as serving choices");
    mars::print_line("kernel registry consistent; {selection}", "selection"_a = line);
}
