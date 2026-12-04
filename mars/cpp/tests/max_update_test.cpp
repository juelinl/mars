// kernels/reduce/max_update.hpp: the dispatched kernels (AVX-512 when built for it) against the
// scalar reference. On slices with repeated documents (within and across 16-entry groups) and
// uneven tails, maxima, sums, touched offsets and document offsets must be identical and in the
// same order, also for 16-bit range offsets (csr), packed entries (bins16) and shifted sums.
#include "kernels/reduce/max_update.hpp"
#include <fmt/format.h>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <vector>
#include "core/print.hpp"
using namespace mars::kernels::reduce;
using namespace fmt::literals;

namespace mars::test {

static void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    std::mt19937 random(30092026);
    for (int trial = 0; trial < 400; ++trial) {
        const size_t width = size_t(1) << (4 + trial % 10), n = random() % (3 * width + 40);
        const int lo = int(random() % 1000) * int(width);
        const size_t distinct =
            trial % 3 == 0 ? std::max<size_t>(1, width / 16) : width;  // heavy repeats
        std::vector<int> ids(n);
        std::vector<float> scores(n);
        for (size_t j = 0; j < n; ++j) {
            ids[j] = lo + int(random() % distinct);
            scores[j] = float(1 + random() % 1000) / 128;
        }
        std::vector<uint16_t> offsets(n);
        for (size_t j = 0; j < n; ++j)
            offsets[j] = uint16_t(ids[j] - lo);
        std::vector<float> max_a(width, 0), max_b(width, 0), sum_a(width, 0), sum_b(width, 0),
            max_c(width, 0), sum_c(width, 0);
        std::vector<int> touched_a(width + 16), touched_b(width + 16), docs_a(width + 16),
            docs_b(width + 16), touched_c(width + 16), docs_c(width + 16);
        size_t docs_na = 0, docs_nb = 0, docs_nc = 0;
        for (int token = 0; token < 3; ++token) {  // several tokens: sums accumulate across them
            const size_t split = n ? random() % (n + 1) : 0;
            size_t ma = max_update_scalar(
                ids.data(), scores.data(), split, lo, max_a.data(), touched_a.data());
            ma += max_update_scalar(ids.data() + split,
                                    scores.data() + split,
                                    n - split,
                                    lo,
                                    max_a.data(),
                                    touched_a.data() + ma);
            size_t mb =
                max_update(ids.data(), scores.data(), split, lo, max_b.data(), touched_b.data());
            mb += max_update(ids.data() + split,
                             scores.data() + split,
                             n - split,
                             lo,
                             max_b.data(),
                             touched_b.data() + mb);
            size_t mc =
                max_update(offsets.data(), scores.data(), split, 0, max_c.data(), touched_c.data());
            mc += max_update(offsets.data() + split,
                             scores.data() + split,
                             n - split,
                             0,
                             max_c.data(),
                             touched_c.data() + mc);
            check(ma == mb && ma == mc, "touched count");
            for (size_t i = 0; i < ma; ++i)
                check(touched_a[i] == touched_c[i], "16-bit touched order");
            for (size_t o = 0; o < width; ++o)
                check(max_a[o] == max_c[o], "16-bit maxima");
            docs_nc += sum_and_clear(
                touched_c.data(), mc, max_c.data(), sum_c.data(), docs_c.data() + docs_nc);
            for (size_t i = 0; i < ma; ++i)
                check(touched_a[i] == touched_b[i], "touched order");
            for (size_t o = 0; o < width; ++o)
                check(max_a[o] == max_b[o], "maxima");
            docs_na += sum_and_clear_scalar(
                touched_a.data(), ma, max_a.data(), sum_a.data(), docs_a.data() + docs_na);
            docs_nb += sum_and_clear(
                touched_b.data(), mb, max_b.data(), sum_b.data(), docs_b.data() + docs_nb);
            check(docs_na == docs_nb, "document count");
            for (size_t i = 0; i < docs_na; ++i)
                check(docs_a[i] == docs_b[i], "document order");
            for (size_t o = 0; o < width; ++o)
                check(sum_a[o] == sum_b[o] && max_b[o] == 0, "sums / cleared maxima");
        }
    }
    // Packed entries (offset | integer score << 16, the bins16 regroup): the same maxima and
    // touched order as fp32 slices of the same integer scores.
    for (int trial = 0; trial < 400; ++trial) {
        const size_t width = size_t(1) << (4 + trial % 13), n = random() % (3 * width + 40);
        const size_t distinct = trial % 3 == 0 ? std::max<size_t>(1, width / 16) : width;
        std::vector<uint16_t> offsets(n);
        std::vector<float> scores(n);
        std::vector<uint32_t> packed(n);
        for (size_t j = 0; j < n; ++j) {
            offsets[j] = uint16_t(random() % distinct);
            const uint32_t units = 1 + uint32_t(random() % 65535);
            scores[j] = float(units);
            packed[j] = offsets[j] | units << 16;
        }
        std::vector<float> max_a(width, 0), max_b(width, 0);
        std::vector<int> touched_a(width + 16), touched_b(width + 16);
        const size_t split = n ? random() % (n + 1) : 0;
        size_t ma = max_update_scalar(
            offsets.data(), scores.data(), split, 0, max_a.data(), touched_a.data());
        ma += max_update_scalar(offsets.data() + split,
                                scores.data() + split,
                                n - split,
                                0,
                                max_a.data(),
                                touched_a.data() + ma);
        size_t mb = max_update_packed(packed.data(), split, max_b.data(), touched_b.data());
        mb += max_update_packed(
            packed.data() + split, n - split, max_b.data(), touched_b.data() + mb);
        check(ma == mb, "packed touched count");
        for (size_t i = 0; i < ma; ++i)
            check(touched_a[i] == touched_b[i], "packed touched order");
        for (size_t o = 0; o < width; ++o)
            check(max_a[o] == max_b[o], "packed maxima");
        check(max_update_packed_scalar(
                  packed.data(), n, std::vector<float>(width, 0).data(), touched_a.data()) <= n,
              "packed scalar");
    }
    // Shifted sums (missing-token fill): base plus the sum over a document's tokens of (maximum +
    // the token's shift), negative shifts included. Dispatched, scalar and this model must agree
    // exactly on integer scores.
    for (int trial = 0; trial < 200; ++trial) {
        const size_t width = size_t(1) << (4 + trial % 12), n = random() % (3 * width + 40);
        const size_t distinct = trial % 3 == 0 ? std::max<size_t>(1, width / 16) : width;
        const float base = float(1 << 19);
        std::vector<float> max_a(width, 0), max_b(width, 0), sum_a(width, 0), sum_b(width, 0),
            model(width, 0);
        std::vector<int> touched_a(width + 16), touched_b(width + 16), docs_a(width + 16),
            docs_b(width + 16);
        std::vector<bool> seen(width, false);
        size_t docs_na = 0, docs_nb = 0;
        for (int token = 0; token < 32; ++token) {
            const float shift = float(int(random() % 401) - 300);
            std::vector<uint32_t> packed(n);
            for (size_t j = 0; j < n; ++j)
                packed[j] = uint32_t(random() % distinct) | (1 + uint32_t(random() % 896)) << 16;
            const size_t ma =
                max_update_packed_scalar(packed.data(), n, max_a.data(), touched_a.data());
            const size_t mb = max_update_packed(packed.data(), n, max_b.data(), touched_b.data());
            check(ma == mb, "shifted: touched count");
            for (size_t i = 0; i < ma; ++i) {
                const int o = touched_a[i];
                if (!seen[o])
                    model[o] = base, seen[o] = true;
                model[o] += max_a[o] + shift;
            }
            docs_na += sum_and_clear_shifted_scalar(touched_a.data(),
                                                    ma,
                                                    max_a.data(),
                                                    sum_a.data(),
                                                    docs_a.data() + docs_na,
                                                    shift,
                                                    base);
            docs_nb += sum_and_clear_shifted(touched_b.data(),
                                             mb,
                                             max_b.data(),
                                             sum_b.data(),
                                             docs_b.data() + docs_nb,
                                             shift,
                                             base);
            check(docs_na == docs_nb, "shifted: document count");
            for (size_t i = 0; i < docs_na; ++i)
                check(docs_a[i] == docs_b[i], "shifted: document order");
            for (size_t o = 0; o < width; ++o)
                check(sum_a[o] == sum_b[o] && sum_a[o] == model[o] && max_b[o] == 0,
                      "shifted: sums");
        }
    }
    mars::print_line("max_update ({isa}) matches the scalar reference", "isa"_a = max_update_isa());
}
