// 1-bit refinement on AVX-512 VNNI and AVX-512 BW (kernels/refine/one_bit_vnni.hpp,
// one_bit_avx512bw.hpp) must equal, bit for bit, an exact scalar model of the AMX kernels'
// arithmetic and, with AMX-INT8, the AMX kernels themselves (rows). Cases: int8 and int16 queries
// (int16: VNNI only); token counts around the 6- and 12-token register tiles and the 16-token query
// groups; 320 dimensions, past the BW kernel's 256-dimension int16 pass; fp32 and no factors; the
// flat_store layout. The VNNI cases are skipped without AVX-512 VNNI.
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
#include "kernels/refine/one_bit_avx512bw.hpp"
#include "kernels/refine/one_bit_vnni.hpp"
#include "kernels/refine/refine_tables.hpp"
#include "kernels/rerank/residual.hpp"
#include "search/one_bit_index.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "tests/test_index.hpp"
#include "tests/test_team.hpp"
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

one_bit_index make_index(const std::vector<int>& lens, size_t dim, uint32_t seed) {
    const size_t n = std::accumulate(lens.begin(), lens.end(), size_t(0));
    auto index = mars::test::test_one_bit_index(n, dim, 1);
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
    mars::test::encode_rows(index, data.data());
    index.set_document_lengths(lens);
    return index;
}

// The exact model: each query token quantized as residual_int::build_layout does (code bits 0); per
// (query token, document token) the integer sum of the query over the token's set bits, then
// (sum * s_q - cb1_q) * f_t as one fused multiply-subtract and one multiply in single precision;
// maxima per query token, summed in order. Without factors the integer maxima are converted once.
struct reference {
    size_t num_query_tokens, dim;
    std::vector<int32_t> q;  // num_query_tokens x dim
    std::vector<float> scale, cb1;

    reference(const std::vector<query_object>& queries, size_t dim, size_t qbits)
        : num_query_tokens(queries.size()), dim(dim) {
        const int64_t qmax =
            qbits == 8 ? 127
                       : std::min<int64_t>(32639, ((int64_t(1) << 31) - 1) / int64_t(dim) - 128);
        q.resize(num_query_tokens * dim);
        for (size_t i = 0; i < num_query_tokens; ++i) {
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
            return -std::numeric_limits<float>::infinity() * float(num_query_tokens);
        float sum = 0;
        for (size_t i = 0; i < num_query_tokens; ++i) {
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
    const bool vnni = residual_vnni_available();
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
            const size_t pd = index.shape.padded_dim, stride = pd / 8;
            std::mt19937 rng(5 + unsigned(dim));
            std::normal_distribution<float> normal(0.f, 1.f);
            const auto* all_codes = reinterpret_cast<const uint8_t*>(index.codes.data());
            // 1. The kernel on token-major codes against the model and the AMX kernels.
            for (size_t num_query_tokens : {1, 15, 16, 17, 32, 33, 48}) {
                std::vector<float> rotated(num_query_tokens * pd);
                for (auto& x : rotated)
                    x = normal(rng);
                std::vector<query_object> queries;
                for (size_t q = 0; q < num_query_tokens; ++q)
                    queries.emplace_back(rotated.data() + q * pd, pd, 4);
                for (size_t qbits : {8, 16}) {
                    residual_int::query_layout layout;
                    residual_int::build_layout(
                        queries.data(), num_query_tokens, pd, 0, layout, qbits);
                    const reference ref(queries, pd, qbits);
                    for (size_t q = 0; q < num_query_tokens; ++q)
                        check(same(layout.scale[q], ref.scale[q]), "query scale");
                    for (size_t doc = 0; doc < lens.size(); ++doc) {
                        const size_t start = index.shape.document_offsets[doc],
                                     n = index.shape.doc_len(doc);
                        const uint8_t* codes = all_codes + start * stride;
                        const float* f = index.factors.data() + start;
                        for (const float* factors : {f, (const float*)nullptr}) {
                            const float want = ref.score(codes, factors, n);
                            const std::string where = " dim " + std::to_string(pd) + " nq " +
                                                      std::to_string(num_query_tokens) + " q" +
                                                      std::to_string(qbits) + " tokens " +
                                                      std::to_string(n);
                            if (qbits == 8) {
                                check(
                                    same(one_bit_maxsim_avx512bw(layout, codes, factors, n), want),
                                    "avx512bw differs from the exact model:" + where);
                                ++kernel_cases;
                            }
                            if (qbits == 8 && !factors) {  // winners, for adaptive_cut's variance
                                std::vector<int32_t> win(num_query_tokens, -7), bw(win);
                                one_bit_argmax_avx512bw(layout, codes, n, bw.data());
                                if (vnni)
                                    one_bit_argmax_vnni(layout, codes, n, win.data());
                                for (size_t i = 0; i < num_query_tokens; ++i) {
                                    check(bw[i] == ref.winner(codes, n, i),
                                          "avx512bw argmax differs from the exact model:" + where);
                                    check(!vnni || win[i] == bw[i],
                                          "vnni argmax differs from the exact model:" + where);
                                }
                                ++argmax_cases;
                            }
                            if (!vnni)
                                continue;
                            const float got = one_bit_maxsim_vnni(layout, codes, factors, n);
                            check(same(got, want), "vnni differs from the exact model:" + where);
                            ++kernel_cases;
                            if (!n || !amx)
                                continue;
                            std::vector<uint64_t> words(n * stride / 8);
                            std::memcpy(words.data(), codes, n * stride);
                            check(same(got, one_bit_maxsim_amx(layout, words.data(), factors, n)),
                                  "vnni differs from AMX (rows)");
                        }
                    }
                }
            }
            // 2. The flat layout through flat_store (no factors), against the model and against AMX.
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
            {
                const std::string name = "8-aligned-nofactor";
                const std::string path = std::string(directory) + "/flat-" + std::to_string(pd);
                search::build_disk_flat(index, path, mars::test::loading_team());
                search::flat_store store(path, index, mars::test::loading_team());
                const size_t qbits = 8;  // the flat store's refinement query is 8-bit
                for (const auto kernel : {refine_kernel::kVnni, refine_kernel::kAvx512bw}) {
                    if (kernel == refine_kernel::kVnni && !vnni)
                        continue;
                    const std::string kernel_name = refine_kernel_name(kernel);
                    store.use_refine(kernel);
                    refine_tables tables;
                    store.prepare_refine(queries.data(), 32, tables);
                    check(tables.vnni == (kernel == refine_kernel::kVnni) &&
                              tables.avx512bw == (kernel == refine_kernel::kAvx512bw) &&
                              !tables.amx && !tables.has_rows,
                          kernel_name + " tables");
                    const auto got =
                        store.fetch_and_score(team, docs, tables, queries.data(), 32, false);
                    const reference ref(queries, pd, qbits);
                    for (size_t i = 0; i < docs.size(); ++i) {
                        const size_t doc = docs[i], n = index.shape.doc_len(doc),
                                     start = index.shape.document_offsets[doc];
                        const float want = ref.score(all_codes + start * stride, nullptr, n);
                        check(same(got.scores[i], want),
                              "flat_store " + kernel_name +
                                  " differs from the exact model: " + name + " q" +
                                  std::to_string(qbits) + " tokens " + std::to_string(n));
                        check(same(store.score_record(
                                       doc, got.records[i], tables, queries.data(), 32),
                                   want),
                              "score_record");
                        ++store_cases;
                    }
                    if (amx) {
                        store.use_refine(refine_kernel::kAmx);
                        refine_tables t;
                        store.prepare_refine(queries.data(), 32, t);
                        const auto a =
                            store.fetch_and_score(team, docs, t, queries.data(), 32, false);
                        check(!std::memcmp(a.scores.data(), got.scores.data(), 4 * docs.size()),
                              "flat_store " + kernel_name + " differs from AMX: " + name);
                    }
                }
                std::filesystem::remove(path);
            }
        }
        mars::print_line(
            "refine vnni and avx512bw: {kernel_cases} kernel and {store_cases} flat_store scores equal the exact "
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
