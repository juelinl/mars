#pragma once
// One query's prepared one-bit refinement tables, built once per query (flat_store::prepare_refine
// during query preparation) and read by every worker. By `bits`:
//   16: split 16-bit FastScan tables (score_documents_1bit in refine/one_bit_avx512.hpp);
//    8: 8-bit tables (score_documents_1bit8).
// Or, for the AMX, VNNI and AVX-512 BW kernels (refine/one_bit_amx.hpp, one_bit_vnni.hpp,
// one_bit_avx512bw.hpp), the integer query (int16 or int8 by `bits`) in `rows`.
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
    // AMX on 8-token flat records: the query as the second operand (document tokens as tile
    // rows), built when the flat file's records are token-major (one_bit_maxsim_amx).
    residual_int::query_layout rows;
    bool has_rows = false;
    bool vnni = false;      // AVX-512 VNNI: `rows` only (amx and has_rows false)
    bool avx512bw = false;  // AVX-512 BW: `rows` only, the VNNI kernel's scores
};

// FastScan tables for num_query_tokens query tokens (padded_dim each) at `bits` precision.
inline void prepare_lut_tables(const query_object* queries,
                               size_t num_query_tokens,
                               size_t padded_dim,
                               size_t bits,
                               refine_tables& out) {
    out.bits = bits;
    out.amx = false;
    out.vnni = false;
    out.avx512bw = false;
    out.luts.clear();
    for (size_t q = 0; q < num_query_tokens; ++q)
        out.luts.emplace_back(
            std::make_unique<rabitq::Lut<float>>(queries[q].rotated_query, padded_dim, bits == 16));
}
}  // namespace mars::kernels
