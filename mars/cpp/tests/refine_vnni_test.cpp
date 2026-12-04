// 1-bit refinement on AVX-512 VNNI (kernels/refine/one_bit_vnni.hpp) must equal, bit for bit, an
// exact scalar model of the AMX kernels' arithmetic and, with AMX-INT8, the AMX kernels themselves
// (rows, FastScan blocks). Cases: int8 and int16 queries; token counts around the 6- and
// 12-token register tiles and the 16-token query groups; fp32, fp16 and no factors; every
// flat_store layout. Skips (passes) without AVX-512 VNNI.
#include <fmt/format.h>
#include <immintrin.h>
#include <unistd.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/print.hpp"
#include "core/query.hpp"
#include "core/rabitq/fastscan.hpp"
#include "exec/team.hpp"
#include "kernels/refine/one_bit_amx.hpp"
#include "kernels/refine/one_bit_vnni.hpp"
#include "kernels/refine/refine_tables.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/index.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
using namespace mars;
using namespace mars::kernels;
using namespace fmt::literals;

namespace mars::test {

void check(bool x, const std::string& what) {
    if (!x)
        throw std::runtime_error(what);
}

bool same(float a, float b) {
    return !std::memcmp(&a, &b, sizeof(float));
}

mvr_index make_index(const std::vector<int>& lens, size_t dim, uint32_t seed) {
    const size_t n = std::accumulate(lens.begin(), lens.end(), size_t(0));
    mvr_index index(n, dim, 1, 3);
    std::vector<float> data(n * dim);
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.f, 1.f);
    for (size_t t = 0; t < n; ++t) {
        float norm = 0;
        for (size_t d = 0; d < dim; ++d) {
            auto& x = data[t * dim + d];
            x = normal(rng);
            norm += x * x;
        }
        for (size_t d = 0; d < dim; ++d)
            data[t * dim + d] /= std::sqrt(norm);
    }
    index.quantize(data.data());
    index.set_doc_mapping(lens);
    return index;
}

// The exact model: each query token quantized as residual_int::build_layout does (code bits 0); per
// (query token, document token) the integer sum of the query over the token's set bits, then
// (sum * s_q - cb1_q) * f_t as one fused multiply-subtract and one multiply in single precision;
// maxima per query token, summed in order. Without factors the integer maxima are converted once.
struct reference {
    size_t nq, dim;
    std::vector<int32_t> q;  // nq x dim
    std::vector<float> scale, cb1;

    reference(const std::vector<query_object>& queries, size_t dim, size_t qbits)
        : nq(queries.size()), dim(dim) {
        const int64_t qmax =
            qbits == 8 ? 127
                       : std::min<int64_t>(32639, ((int64_t(1) << 31) - 1) / int64_t(dim) - 128);
        q.resize(nq * dim);
        for (size_t i = 0; i < nq; ++i) {
            const float* x = queries[i].rotated_query;
            float peak = 0;
            for (size_t d = 0; d < dim; ++d)
                peak = std::max(peak, std::abs(x[d]));
            const float s = peak > 0 ? peak / float(qmax) : 1.f;
            scale.push_back(s);
            cb1.push_back(queries[i].cb1_sumq);
            for (size_t d = 0; d < dim; ++d)
                q[i * dim + d] = int32_t(std::clamp<long>(std::lrint(x[d] / s), -qmax, qmax));
        }
    }

    float score(const uint8_t* codes, const float* factors, size_t count) const {
        if (!count)
            return -std::numeric_limits<float>::infinity() * float(nq);
        float sum = 0;
        for (size_t i = 0; i < nq; ++i) {
            float best = -std::numeric_limits<float>::infinity();
            int32_t top = std::numeric_limits<int32_t>::min();
            for (size_t t = 0; t < count; ++t) {
                int32_t total = 0;
                for (size_t d = 0; d < dim; ++d)
                    if (codes[t * (dim / 8) + d / 8] >> (d % 8) & 1)
                        total += q[i * dim + d];
                if (factors)
                    best = std::max(best, std::fma(float(total), scale[i], -cb1[i]) * factors[t]);
                else
                    top = std::max(top, total);
            }
            sum += factors ? best : std::fma(float(top), scale[i], -cb1[i]);
        }
        return sum;
    }

    // Query token i's winning token: the first with the largest integer sum, or -1 for an empty
    // document.
    int32_t winner(const uint8_t* codes, size_t count, size_t i) const {
        int32_t top = std::numeric_limits<int32_t>::min(), at = -1;
        for (size_t t = 0; t < count; ++t) {
            int32_t total = 0;
            for (size_t d = 0; d < dim; ++d)
                if (codes[t * (dim / 8) + d / 8] >> (d % 8) & 1)
                    total += q[i * dim + d];
            if (total > top)
                top = total, at = int32_t(t);
        }
        return at;
    }
};

}  // namespace mars::test

int main() {
    using namespace mars::test;
    if (!residual_vnni_available()) {
        mars::print_line("AVX-512 VNNI unavailable: skipped");
        return 0;
    }
    const bool amx = residual_amx_available();
    char directory[] = "/tmp/mars-refine-vnni-XXXXXX";
    if (!mkdtemp(directory))
        return 1;
    int status = 0;
    try {
        // Every remainder of the 12- and 6-token register tiles, the 16-token AMX tiles and the
        // 32-token blocks, and an empty document.
        const std::vector<int> lens{1,  2,  3,  4,  5,   6,   7,   8,   9,   10, 11, 12, 13,
                                    14, 15, 16, 17, 18,  0,   23,  24,  25,  31, 32, 33, 47,
                                    48, 49, 64, 65, 100, 127, 128, 129, 200, 3,  77};
        size_t kernel_cases = 0, store_cases = 0, argmax_cases = 0;
        for (size_t dim : {64, 128, 320}) {
            const auto index = make_index(lens, dim, 31 + unsigned(dim));
            const size_t pd = index.padded_dim, stride = pd / 8;
            std::mt19937 rng(5 + unsigned(dim));
            std::normal_distribution<float> normal(0.f, 1.f);
            const auto* all_codes = reinterpret_cast<const uint8_t*>(index.one_bit_codes.data());
            // 1. The kernel on token-major codes against the model and the AMX kernels.
            for (size_t nq : {1, 15, 16, 17, 32, 33, 48}) {
                std::vector<float> rotated(nq * pd);
                for (auto& x : rotated)
                    x = normal(rng);
                std::vector<query_object> queries;
                for (size_t q = 0; q < nq; ++q)
                    queries.emplace_back(rotated.data() + q * pd, pd, 4);
                for (size_t qbits : {8, 16}) {
                    residual_int::query_layout layout;
                    residual_int::build_layout(queries.data(), nq, pd, 0, layout, qbits);
                    const reference ref(queries, pd, qbits);
                    for (size_t q = 0; q < nq; ++q)
                        check(same(layout.scale[q], ref.scale[q]), "query scale");
                    fastscan_amx::queries tiles;
                    if (amx)
                        fastscan_amx::prepare(queries.data(), nq, pd, tiles, qbits);
                    for (size_t doc = 0; doc < lens.size(); ++doc) {
                        const size_t start = index.doc_offsets[doc], n = index.doc_len(doc);
                        const uint8_t* codes = all_codes + start * stride;
                        const float* f = index.one_bit_factors.data() + start;
                        for (const float* factors : {f, (const float*)nullptr}) {
                            const float got = one_bit_maxsim_vnni(layout, codes, factors, n);
                            const float want = ref.score(codes, factors, n);
                            check(same(got, want),
                                  "vnni differs from the exact model: dim " + std::to_string(pd) +
                                      " nq " + std::to_string(nq) + " q" + std::to_string(qbits) +
                                      " tokens " + std::to_string(n));
                            ++kernel_cases;
                            if (qbits == 8 && !factors) {  // winners, for adaptive_cut's variance
                                std::vector<int32_t> win(nq, -7);
                                one_bit_argmax_vnni(layout, codes, n, win.data());
                                for (size_t i = 0; i < nq; ++i)
                                    check(win[i] == ref.winner(codes, n, i),
                                          "vnni argmax differs from the exact model: dim " +
                                              std::to_string(pd) + " nq " + std::to_string(nq) +
                                              " tokens " + std::to_string(n));
                                ++argmax_cases;
                            }
                            if (!n)
                                continue;
                            // The same codes in 32-token FastScan blocks, as a 32-aligned flat
                            // record stores them.
                            const size_t blocks = (n + 31) / 32;
                            std::vector<uint8_t> packed(blocks * 32 * stride, 0);
                            for (size_t b = 0; b < blocks; ++b)
                                rabitq::fastscan::pack_codes(pd,
                                                             codes + b * 32 * stride,
                                                             std::min<size_t>(32, n - b * 32),
                                                             packed.data() + b * 32 * stride);
                            check(
                                same(got,
                                     one_bit_maxsim_vnni_blocks(layout, packed.data(), factors, n)),
                                "vnni from FastScan blocks differs from sign codes");
                            if (!amx)
                                continue;
                            std::vector<uint64_t> words(n * stride / 8);
                            std::memcpy(words.data(), codes, n * stride);
                            check(same(got, one_bit_maxsim_amx(layout, words.data(), factors, n)),
                                  "vnni differs from AMX (rows)");
                            check(same(got, fastscan_amx::maxsim(tiles, packed.data(), n, factors)),
                                  "vnni differs from AMX (FastScan blocks)");
                            check(same(got, fastscan_amx::maxsim_signs(tiles, codes, n, factors)),
                                  "vnni differs from AMX (sign codes, query rows)");
                        }
                    }
                }
            }
            // 2. Every flat layout through flat_store, against the model with the factors as stored
            // (rounded to fp16, or none) and against AMX.
            std::vector<float> rotated(32 * pd);
            for (auto& x : rotated)
                x = normal(rng);
            std::vector<query_object> queries;
            for (size_t q = 0; q < 32; ++q)
                queries.emplace_back(rotated.data() + q * pd, pd, 4);
            std::vector<size_t> docs;
            for (size_t d = 0; d < lens.size(); ++d)
                if (lens[d])
                    docs.push_back(d);
            std::reverse(docs.begin(), docs.end());
            const exec::team team(3);
            for (const char* layout : {"32-aligned", "32-compact", "8-aligned", "8-compact"})
                for (const char* suffix : {"", "-fp16", "-nofactor"}) {
                    const std::string name = std::string(layout) + suffix;
                    const std::string path =
                        std::string(directory) + "/flat-" + std::to_string(pd) + "-" + name;
                    const auto options = search::flat_layout_options(name);
                    search::build_disk_flat(index, path, nullptr, options);
                    search::flat_store store(path, index);
                    for (size_t qbits : {8, 16}) {
                        store.use_refine(refine_kernel::vnni, qbits);
                        refine_tables tables;
                        store.prepare_refine(queries.data(), 32, tables);
                        check(tables.vnni && !tables.amx && !tables.has_rows, "vnni tables");
                        const auto got =
                            store.fetch_and_score(team, docs, tables, queries.data(), 32, false);
                        const reference ref(queries, pd, qbits);
                        for (size_t i = 0; i < docs.size(); ++i) {
                            const size_t doc = docs[i], n = index.doc_len(doc),
                                         start = index.doc_offsets[doc];
                            std::vector<float> f(index.one_bit_factors.begin() + start,
                                                 index.one_bit_factors.begin() + start + n);
                            if (options.scales == "fp16")
                                for (auto& x : f)
                                    x = _cvtsh_ss(_cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT));
                            const float want =
                                ref.score(all_codes + start * stride,
                                          options.scales == "none" ? nullptr : f.data(),
                                          n);
                            check(same(got.scores[i], want),
                                  "flat_store vnni differs from the exact model: " + name + " q" +
                                      std::to_string(qbits) + " tokens " + std::to_string(n));
                            check(same(store.score_record(
                                           doc, got.records[i], tables, queries.data(), 32),
                                       want),
                                  "score_record");
                            ++store_cases;
                        }
                        if (amx) {
                            store.use_refine(refine_kernel::amx, qbits);
                            refine_tables t;
                            store.prepare_refine(queries.data(), 32, t);
                            const auto a =
                                store.fetch_and_score(team, docs, t, queries.data(), 32, false);
                            check(!std::memcmp(a.scores.data(), got.scores.data(), 4 * docs.size()),
                                  "flat_store vnni differs from AMX: " + name);
                        }
                    }
                    std::filesystem::remove(path);
                }
        }
        mars::print_line(
            "refine vnni: {kernel_cases} kernel and {store_cases} flat_store scores equal the exact "
            "model{amx}; {argmax_cases} argmax cases",
            "kernel_cases"_a = kernel_cases,
            "store_cases"_a = store_cases,
            "amx"_a = amx ? " and AMX, bit for bit"
                          : " bit for bit (no AMX here: AMX comparison skipped)",
            "argmax_cases"_a = argmax_cases);
    } catch (const std::exception& e) {
        mars::print_stderr("FAIL: {error}", "error"_a = e.what());
        status = 1;
    }
    std::filesystem::remove_all(directory);
    return status;
}
