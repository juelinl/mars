// kernels/registry.hpp and kernels/signs/unpack_signs.hpp. The registry must list exactly one
// available scalar reference per operation, and plan_kernels must resolve auto per CPU and reject
// unavailable or invalid requests. Sign unpacking: the AVX-512 gather path must equal the scalar
// loop and a direct decode of the FastScan block layout, over strides and token ranges.
#include <fmt/format.h>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/print.hpp"
#include "kernels/registry.hpp"
#include "kernels/signs/unpack_signs.hpp"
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
    const auto line = kernels::describe_selection(kernels::plan_kernels({"lut", 8, "blocked", 16}));
    check(line.find("refine_1bit=lut(avx512) q8 rerank=blocked(avx512) [") == 0,
          "selection line: " + line);
    // The plan resolves names once: auto picks per CPU; unavailable kernels and invalid bits fail.
    auto fails = [](const kernels::kernel_request& r) {
        try {
            kernels::plan_kernels(r);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    const bool amx = kernels::residual_amx_available(), vnni = kernels::residual_vnni_available();
    const auto automatic = kernels::plan_kernels({"auto", 16, "auto", 16});
    check(automatic.refine ==
                  (amx ? kernels::refine_kernel::amx : kernels::refine_kernel::fastscan) &&
              automatic.rerank == (amx    ? kernels::residual_kernel::amx
                                   : vnni ? kernels::residual_kernel::vnni
                                          : kernels::residual_kernel::blocked),
          "auto plan");
    check(fails({"amx", 8, "blocked", 16}) == !amx && fails({"lut", 8, "amx", 16}) == !amx,
          "amx availability");
    check(fails({"vnni", 8, "blocked", 16}) == !vnni &&
              fails({"vnni", 16, "blocked", 16}) == !vnni && fails({"vnni", 4, "blocked", 16}) &&
              fails({"vnni", 1, "blocked", 16}),
          "refine vnni: availability; query bits 8 and 16 only");
    if (vnni)
        check(kernels::plan_kernels({"vnni", 8, "vnni", 16}).refine == kernels::refine_kernel::vnni,
              "vnni plan");
    check(fails({"lut", 8, "amx", 8}) == !amx && fails({"lut", 8, "vnni", 8}) &&
              fails({"lut", 8, "amx8", 16}),
          "rerank query bits 8 is AMX only, requested by bits");
    if (amx)
        check(kernels::plan_kernels({"lut", 8, "amx", 8}).rerank == kernels::residual_kernel::amx8,
              "amx8");
    check(fails({"lut", 12, "blocked", 16}) && fails({"lut", 8, "blocked", 4}) &&
              fails({"fast", 8, "blocked", 16}),
          "invalid requests");
    check(line.find("scalar") == std::string::npos, "references are not listed as serving choices");
    std::mt19937 rng(7);
    for (size_t stride : {8, 16, 24, 48}) {
        const size_t blocks = 3;
        std::vector<uint8_t> packed(blocks * 32 * stride);
        for (auto& b : packed)
            b = uint8_t(rng());
        // Byte b of a token's code, decoded from its 32-token block: the low nibble comes from
        // column c of row b and the high nibble from column c + 16, where c interleaves the lanes.
        auto expected = [&](size_t token, size_t b) {
            const size_t lane = token % 32, column = 2 * (lane % 8) + (lane % 16) / 8;
            const unsigned shift = lane >= 16 ? 4 : 0;
            const uint8_t* block = packed.data() + (token / 32) * stride * 32;
            return uint8_t(((block[b * 32 + column] >> shift) & 15) |
                           (((block[b * 32 + column + 16] >> shift) & 15) << 4));
        };
        for (size_t first : {0, 5, 31, 32, 60})
            for (size_t count : {1, 17, 33}) {
                if (first + count > blocks * 32)
                    continue;
                std::vector<uint8_t> fast(count * stride), slow(count * stride);
                kernels::unpack_packed_signs(packed.data(), stride, first, count, fast.data());
                kernels::unpack_packed_signs_scalar(
                    packed.data(), stride, first, count, slow.data());
                check(fast == slow, "gather and scalar unpacking differ");
                for (size_t t = 0; t < count; ++t)
                    for (size_t b = 0; b < stride; ++b)
                        check(slow[t * stride + b] == expected(first + t, b), "unpacked byte");
            }
    }
    mars::print_line("kernel registry consistent; {selection}", "selection"_a = line);
}
