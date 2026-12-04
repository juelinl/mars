#pragma once
// The index's shared part: dimensions, the rotator, the token-to-document map and, unless the
// index is routing-only, the IVF one-bit codes and inverted lists in DRAM.

#include <cstddef>
#include <fstream>
#include <string>
#include <vector>
#include "core/token_types.hpp"

#include "core/aligned_allocator.hpp"
#include "core/query.hpp"
#include "core/rabitq/rotator.hpp"
#include "search/stages/routing/ivf_pg.hpp"

namespace mars::storage {
struct ivf_source;
}

namespace mars {

// What mvr_index loads.
enum class quantized_payload_mode {
    // The IVF one-bit codes and factors and the inverted lists, in memory while a bundle is built.
    OneBitOnly,
    // Dimensions and the rotator only: no document codes or factors and no token-to-document
    // map. Used when every tier is served from its own files.
    RoutingOnly,
};

// The loaded index. Owns `rotator` and `ivf`.
struct mvr_index {
    // Borrowed view for building or validating a persisted IVF (storage/persisted_ivf.hpp).
    operator storage::ivf_source() const;

    size_t n;           // number of vectors
    size_t d;           // dimension
    size_t n_clusters;  // number of clusters
    size_t ex_bits;     // n_bits = 1 + ex_bits
    size_t padded_dim;  // dimension padded to a multiple of 64 (the rotator's size)
    mars::rabitq::Rotator<float>* rotator;

    ivf_pg* ivf = nullptr;

    aligned_vector_64<char> one_bit_codes;
    std::vector<char> ex_codes;
    std::vector<float> one_bit_factors;
    std::vector<float> ex_factors;

    size_t num_docs;
    std::vector<doc_id_t> doc_ids;  // each token's document, size n
    // First token of each document, size num_docs + 1 (the last is n).
    std::vector<doc_offset_t> doc_offsets;

    float (*ip_func)(const float*, const uint8_t*, size_t);  // inner product for ex_bits codes

    // Loads a bundle's rotation.bin (routing-only). No routing graph is loaded: search routes with
    // the bundle's router (search::router_pg); builders do not route.
    mvr_index(const std::string& filename, quantized_payload_mode payload_mode);
    // An empty index of n vectors to encode with quantize().
    mvr_index(size_t n, size_t d, size_t n_clusters, size_t ex_bits);
    // A one-bit index held in memory during index construction. Owns `owned_rotator`. Codes are
    // n x padded_dim / 8 bytes with one factor per token; the inverted lists come from external
    // routing.
    mvr_index(size_t d,
              mars::rabitq::Rotator<float>* owned_rotator,
              aligned_vector_64<char> codes,
              std::vector<float> factors,
              std::vector<token_id_t> inv_list,
              std::vector<size_t> cluster_pos,
              const std::vector<int>& doc_lens);
    ~mvr_index();

    // Rotates `data` (n x d floats) and encodes it into the one-bit and extended codes.
    void quantize(const float* data);

    // Sets doc_offsets, and doc_ids unless the index is routing-only, from the document lengths.
    void set_doc_mapping(const std::vector<int>& doc_lens);

    // A document's token count. Inline: called per document in refinement and reranking.
    size_t doc_len(size_t doc_id) const { return doc_offsets[doc_id + 1] - doc_offsets[doc_id]; }

    void load(const std::string& filename);

private:
    quantized_payload_mode requested_payload_mode_ = quantized_payload_mode::OneBitOnly;
    quantized_payload_mode loaded_payload_mode_ = quantized_payload_mode::OneBitOnly;
};

}  // namespace mars
