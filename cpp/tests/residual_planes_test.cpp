// The high and low planes of the 8-bit residual (residual_store.hpp: residual_plane_records,
// residual_plane_record). The planes keep the 8-bit file's document order, and a record rebuilt
// from its two planes equals the 8-bit file's bytes, codes and factors. The high plane, scored by
// the 4-bit scalar kernel with 4-bit query objects, equals the 8-bit MaxSim with every code's low
// 4 bits at their midpoint 7.5, the value progressive reranking's bounds are built around.
#include <fmt/format.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/print.hpp"
#include "core/query.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/stages/rerank/residual_format.hpp"
#include "search/stages/rerank/residual_store.hpp"
using namespace mars;
namespace file_format = mars::search::residual_format;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        constexpr size_t padded = 128, record8 = padded + 4, record4 = padded / 2 + 4;
        std::mt19937 rng(7);
        std::vector<int> lens(300);
        for (auto& l : lens)
            l = rng() % 10 == 0 ? 0 : int(1 + rng() % 40);  // some empty documents
        const size_t docs = lens.size();
        std::vector<uint64_t> first(docs + 1, 0);
        for (size_t d = 0; d < docs; ++d)
            first[d + 1] = first[d] + uint64_t(lens[d]);
        const size_t n = first[docs];
        std::vector<uint8_t> records(n * record8);
        std::uniform_real_distribution<float> scale(0.001f, 0.01f);
        for (size_t t = 0; t < n; ++t) {
            for (size_t d = 0; d < padded; ++d)
                records[t * record8 + d] = uint8_t(rng());
            const float f = scale(rng);
            std::memcpy(&records[t * record8 + padded], &f, 4);
        }
        std::vector<uint32_t> order(docs);
        std::iota(order.begin(), order.end(), 0u);
        std::shuffle(order.begin(), order.end(), rng);
        const std::array<uint64_t, 7> identity{n, padded, padded, docs, 11, 22, 33};
        auto image8 =
            search::grouped_residual_image(identity, lens, padded, 8, &order, records.data());
        // The planes as mars_build writes them: each token's plane records (residual_plane_records)
        // in the 8-bit file's document order. Laid out a few pages at a time
        // (grouped_residual_stream, as the build streams them) so that documents cross window
        // boundaries, they equal the in-memory images byte for byte.
        auto plane_records = [&](bool is_high) {
            std::vector<uint8_t> out(n * (is_high ? record4 : padded / 2));
            search::residual_plane_records(records.data(), n, padded, is_high, out.data());
            return out;
        };
        const auto high_records = plane_records(true), low_codes = plane_records(false);
        auto high =
            search::grouped_residual_image(identity, lens, padded, 4, &order, high_records.data());
        auto low = search::grouped_residual_image(
            identity, lens, padded, 4, &order, low_codes.data(), false);
        for (const bool is_high : {true, false}) {
            const io::byte_buffer& image = is_high ? high : low;
            const auto& recs = is_high ? high_records : low_codes;
            const size_t rec = is_high ? record4 : padded / 2;
            std::vector<uint8_t> streamed;
            uint64_t next = 0;
            const uint64_t bytes = search::grouped_residual_stream(
                identity,
                lens,
                padded,
                4,
                &order,
                3 * 4096,
                [&](size_t first_token, size_t tokens, uint8_t* dst) {
                    std::memcpy(dst, recs.data() + first_token * rec, tokens * rec);
                },
                [&](uint64_t offset, const uint8_t* data, uint64_t count) {
                    check(offset == next, "streamed windows arrive in file order");
                    streamed.insert(streamed.end(), data, data + count);
                    next += count;
                },
                is_high);
            check(bytes == image.size() && streamed.size() == image.size() &&
                      !std::memcmp(streamed.data(), image.data(), image.size()),
                  std::string(is_high ? "high" : "low") + " plane: streamed equals the image");
        }
        auto locations = [&](const io::byte_buffer& image) {
            std::vector<file_format::doc_location> loc(docs);
            std::memcpy(loc.data(), image.data() + 128, docs * sizeof(file_format::doc_location));
            return loc;
        };
        const auto loc8 = locations(image8), loc_high = locations(high), loc_low = locations(low);
        file_format::file_header header;
        std::memcpy(&header, high.data() + 8, sizeof(header));
        check(header.residual == 4 && header.num_tokens == n && header.num_docs == docs &&
                  header.signs == 11,
              "plane header: 4-bit, same identity");
        file_format::file_header low_header;
        std::memcpy(&low_header, low.data() + 8, sizeof(low_header));
        check(!std::memcmp(low.data(), file_format::kCodesMagic, 8) && low_header.version == 3 &&
                  low_header.residual == 4 && low_header.num_tokens == n,
              "low plane: a v3 codes-only file");
        // The same low plane in the v2 format, which also stores the 8-bit factors;
        // residual_plane_record still reads it (low_scales true).
        std::vector<uint8_t> low_records(n * (padded / 2 + 4), 0);
        for (size_t t = 0; t < n; ++t) {
            uint8_t* l = low_records.data() + t * (padded / 2 + 4);
            for (size_t k = 0; k < padded; ++k) {
                const uint8_t nib = records[t * record8 + k] & 15u;
                l[k / 16 * 8 + k % 8] |= uint8_t(k % 16 < 8 ? nib : nib << 4);
            }
            std::memcpy(l + padded / 2, &records[t * record8 + padded], 4);
        }
        auto low_v2 =
            search::grouped_residual_image(identity, lens, padded, 4, &order, low_records.data());
        const auto loc_v2 = [&] {
            std::vector<file_format::doc_location> loc(docs);
            std::memcpy(loc.data(), low_v2.data() + 128, docs * sizeof(file_format::doc_location));
            return loc;
        }();
        // The non-empty documents in the order of their bodies in a file.
        auto by_body = [&](const std::vector<file_format::doc_location>& loc) {
            std::vector<uint32_t> o;
            for (uint32_t d = 0; d < docs; ++d)
                if (lens[d])
                    o.push_back(d);
            std::sort(o.begin(), o.end(), [&](uint32_t a, uint32_t b) {
                return loc[a].body < loc[b].body;
            });
            return o;
        };
        check(by_body(loc8) == by_body(loc_high) && by_body(loc8) == by_body(loc_low),
              "planes keep the document order");
        // Rebuilt records equal the 8-bit file's. The high plane's factor is 16 times the 8-bit
        // factor, since its codes are the top 4 bits: one sixteenth of the 8-bit codes' scale.
        std::vector<uint8_t> rebuilt;
        for (size_t d = 0; d < docs; ++d) {
            const size_t count = size_t(lens[d]);
            if (!count)
                continue;
            const uint8_t *h = high.data() + loc_high[d].body, *l = low.data() + loc_low[d].body;
            rebuilt.assign(count * record8, 0);
            search::residual_plane_record(h, l, count, padded, rebuilt.data(), false);
            check(!std::memcmp(rebuilt.data(), image8.data() + loc8[d].body, count * record8),
                  "rebuilt record differs (document " + std::to_string(d) + ")");
            rebuilt.assign(count * record8, 0);
            search::residual_plane_record(
                h, low_v2.data() + loc_v2[d].body, count, padded, rebuilt.data(), true);
            check(
                !std::memcmp(rebuilt.data(), image8.data() + loc8[d].body, count * record8),
                "rebuilt record from a v2 low plane differs (document " + std::to_string(d) + ")");
            for (size_t t = 0; t < count; ++t) {
                float f8, f4;
                std::memcpy(&f8, image8.data() + loc8[d].body + count * padded + t * 4, 4);
                std::memcpy(&f4, h + count * padded / 2 + t * 4, 4);
                check(f4 == 16 * f8, "high plane factor 16 f8");
            }
        }
        // The vectorized rebuild against the byte-wise definition, for every padded width and token
        // counts up to a few AVX-512 steps (tails included), in both low-plane formats.
        for (size_t pw : {16, 32, 48, 64, 96, 128, 256})
            for (size_t count = 0; count <= 9; ++count) {
                const size_t half = pw / 2;
                std::vector<uint8_t> h(count * (half + 4)), l(count * (half + 4)),
                    got(count * (pw + 4) + 64, 0xaa), want(count * (pw + 4) + 64, 0xaa);
                for (auto& b : h)
                    b = uint8_t(rng());
                for (auto& b : l)
                    b = uint8_t(rng());
                for (size_t t = 0; t < count; ++t) {  // finite factors
                    const float f = float(t + 1) * 0.37f, g = float(t + 2) * 0.11f;
                    std::memcpy(h.data() + count * half + 4 * t, &f, 4),
                        std::memcpy(l.data() + count * half + 4 * t, &g, 4);
                }
                for (bool low_scales : {false, true}) {
                    std::fill(got.begin(), got.end(), 0xaa),
                        std::fill(want.begin(), want.end(), 0xaa);
                    for (size_t t = 0; t < count; ++t)
                        for (size_t g = 0; g < pw / 16; ++g)
                            for (size_t j = 0; j < 8; ++j) {
                                const uint8_t hb = h[t * half + 8 * g + j],
                                              lb = l[t * half + 8 * g + j];
                                want[t * pw + 16 * g + j] = uint8_t((hb << 4) | (lb & 15u));
                                want[t * pw + 16 * g + 8 + j] = uint8_t((hb & 0xf0u) | (lb >> 4));
                            }
                    for (size_t t = 0; t < count; ++t) {
                        float f;
                        std::memcpy(
                            &f, (low_scales ? l.data() : h.data()) + count * half + 4 * t, 4);
                        if (!low_scales)
                            f /= 16;
                        std::memcpy(want.data() + count * pw + 4 * t, &f, 4);
                    }
                    search::residual_plane_record(
                        h.data(), l.data(), count, pw, got.data(), low_scales);
                    check(got == want,
                          "vectorized rebuild differs (padded " + std::to_string(pw) + ", count " +
                              std::to_string(count) + (low_scales ? ", v2)" : ", v3)"));
                }
            }
        // The high plane's 4-bit score equals the 8-bit MaxSim at the low plane's midpoint.
        std::vector<float> rotated(4 * padded);
        std::normal_distribution<float> normal;
        for (auto& v : rotated)
            v = normal(rng);
        std::vector<query_object> q4, q8;
        for (size_t i = 0; i < 4; ++i) {
            q4.emplace_back(rotated.data() + i * padded, padded, size_t(4));
            q8.emplace_back(rotated.data() + i * padded, padded, size_t(8));
        }
        size_t checked = 0;
        for (size_t d = 0; d < docs && checked < 40; ++d) {
            const size_t count = size_t(lens[d]);
            if (!count)
                continue;
            std::vector<uint8_t> signs(count * padded / 8);
            for (auto& b : signs)
                b = uint8_t(rng());
            kernels::residual_document doc4;
            doc4.count = count, doc4.padded_dim = padded, doc4.bits = 4;
            doc4.records = high.data() + loc_high[d].body, doc4.sign_words = signs.data();
            const double got = kernels::residual_maxsim_scalar(doc4, q4.data(), q4.size());
            const uint8_t* body8 = image8.data() + loc8[d].body;
            double want = 0;
            for (size_t i = 0; i < q8.size(); ++i) {
                double best = -std::numeric_limits<double>::infinity();
                for (size_t t = 0; t < count; ++t) {
                    float f;
                    std::memcpy(&f, body8 + count * padded + t * 4, 4);
                    double ip = 0;
                    for (size_t k = 0; k < padded; ++k) {
                        uint64_t w;
                        std::memcpy(&w, signs.data() + t * padded / 8 + (k / 64) * 8, 8);
                        const double s = double((w >> (k % 64)) & 1u);
                        ip += double(rotated[i * padded + k]) *
                              (256 * s + (body8[t * padded + k] & 0xf0u) + 7.5);
                    }
                    best = std::max(best, (ip - double(q8[i].cbex_sumq)) * double(f));
                }
                want += best;
            }
            check(std::fabs(got - want) <= 1e-4 * std::max(1.0, std::fabs(want)),
                  "high plane score " + std::to_string(got) + " vs midpoint 8-bit score " +
                      std::to_string(want));
            ++checked;
        }
        mars::print_line(
            "residual planes: {documents} documents, {tokens} tokens; rebuilt records identical, {checked} "
            "high-plane scores equal the 8-bit midpoint scores",
            "documents"_a = docs,
            "tokens"_a = n,
            "checked"_a = checked);
        return 0;
    } catch (const std::exception& e) {
        mars::print_stderr("residual_planes_test: {error}", "error"_a = e.what());
        return 1;
    }
}
