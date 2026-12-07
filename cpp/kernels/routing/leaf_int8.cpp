// Router int8 leaf scores: kernel choice and the scalar reference (leaf_int8.hpp).
#include "kernels/routing/leaf_int8.hpp"
#include <stdexcept>
#include <string>
#include "kernels/rerank/residual.hpp"

namespace mars::kernels::leaf_int8 {
// leaf_int8_vnni.cpp, leaf_int8_amx.cpp (compiled with their ISA flags).
void scores_vnni(const query_rows& q,
                 const int8_t* leaves,
                 const int32_t* sums,
                 size_t blocks,
                 uint32_t token_mask,
                 int32_t* out);
void scores_amx(
    const query_rows& q, const int8_t* leaves, size_t blocks, uint32_t token_mask, int32_t* out);

const char* name(kernel k) {
    return k == kernel::kAmx ? "amx" : k == kernel::kVnni ? "vnni" : "scalar";
}

bool available(kernel k) {
    if (k == kernel::kAmx)
        return residual_amx_available();
    if (k == kernel::kVnni)
        return residual_vnni_available();
    return true;
}

kernel best_available() {
    return available(kernel::kAmx)    ? kernel::kAmx
           : available(kernel::kVnni) ? kernel::kVnni
                                      : kernel::kScalar;
}

// Reference loops over the block layout of leaf_int8.hpp.
namespace {
void scores_scalar(
    const query_rows& q, const int8_t* leaves, size_t blocks, uint32_t token_mask, int32_t* out) {
    const size_t dim = q.dim;
    for (size_t b = 0; b < blocks; ++b) {
        const int8_t* block = leaves + b * block_bytes(dim);
        for (size_t t = 0; t < kMaxTokens; ++t) {
            if (!(token_mask >> t & 1))
                continue;
            const int8_t* row = q.s8.data() + t * dim;
            for (size_t l = 0; l < kBlockLeaves; ++l) {
                int32_t s = 0;
                for (size_t k = 0; k < dim; ++k)
                    s += int32_t(row[k]) * int32_t(block[(k / 4) * 64 + l * 4 + k % 4]);
                out[(b * kMaxTokens + t) * kBlockLeaves + l] = s;
            }
        }
    }
}
}  // namespace

void scores(kernel k,
            const query_rows& q,
            const int8_t* leaves,
            const int32_t* sums,
            size_t blocks,
            uint32_t token_mask,
            int32_t* out) {
    if (q.dim % 64 || q.tokens > kMaxTokens)
        throw std::invalid_argument("leaf_int8: dim % 64, <= 32 tokens");
    if (k == kernel::kAmx)
        scores_amx(q, leaves, blocks, token_mask, out);
    else if (k == kernel::kVnni)
        scores_vnni(q, leaves, sums, blocks, token_mask, out);
    else
        scores_scalar(q, leaves, blocks, token_mask, out);
}
}  // namespace mars::kernels::leaf_int8
