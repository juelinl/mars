#pragma once
// One query's prepared one-bit refinement tables, built once per query (flat_store::prepare_refine
// during query preparation) and read by every worker. By `bits`:
//   16: split 16-bit FastScan tables (score_documents_1bit in refine/one_bit_avx512.hpp);
//    8: 8-bit tables (score_documents_1bit8).
// Or AMX query tiles (refine/one_bit_amx.hpp, int16 or int8 by `bits`), or for the VNNI kernel
// (refine/one_bit_vnni.hpp) the same integer query in `rows`.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <vector>
#include "core/query.hpp"
#include "core/rabitq/lut.hpp"
#include "kernels/refine/one_bit_amx.hpp"

namespace mars::kernels {
struct refine_tables {
    size_t bits = 16;
    bool amx = false;
    // FastScan tables (amx false), one per query token.
    std::vector<std::unique_ptr<rabitq::Lut<float>>> luts;
    fastscan_amx::queries tiles;  // AMX (amx true)
    // AMX on 8-token flat records: the query as the second operand (document tokens as tile
    // rows), built when the flat file's records are token-major (one_bit_maxsim_amx).
    residual_int::query_layout rows;
    bool has_rows = false;
    bool vnni = false;  // AVX-512 VNNI: `rows` only (every flat layout; amx and has_rows false)
};

// FastScan tables for nq query tokens (padded_dim each) at `bits` precision. v070: RaBitQ-Library
// v0.7.0's default 8-bit tables (bits 8; rabitq::Lut's v070 constructor).
inline void prepare_lut_tables(const query_object* queries,
                               size_t nq,
                               size_t padded_dim,
                               size_t bits,
                               refine_tables& out,
                               bool v070 = false) {
    out.bits = bits;
    out.amx = false;
    out.vnni = false;
    out.luts.clear();
    if (v070) {
        if (bits != 8)
            throw std::invalid_argument("the v0.7.0 FastScan table is 8-bit");
        for (size_t q = 0; q < nq; ++q)
            out.luts.emplace_back(std::make_unique<rabitq::Lut<float>>(
                queries[q].rotated_query, padded_dim, rabitq::Lut<float>::v070_tag{}));
        return;
    }
    for (size_t q = 0; q < nq; ++q)
        out.luts.emplace_back(
            std::make_unique<rabitq::Lut<float>>(queries[q].rotated_query, padded_dim, bits == 16));
}
}  // namespace mars::kernels
