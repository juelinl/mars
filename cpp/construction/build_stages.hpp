#pragma once
// The stages of mars_build (construction/onepass_build.hpp), each a function from the previous
// stage's artifact to its own. Each artifact is a struct that owns its arrays, so the orchestrator
// frees an array the moment no later stage needs it, and the peak memory is that of the one-pass
// build. Two stages stream instead of staying in memory, because their whole output would not fit:
// the raw pass spills the 8-bit residual records and the training sample to the drives
// (build_spill.hpp), and the residual planes are laid out window by window from that spill
// (build_output.hpp writes them). Every other stage is memory to memory, and a test can compare
// its output with the file the build writes from it (build_stages_test).
//
//   corpus           document lengths and shape (load_corpus)
//   raw_pass         -> encoded_corpus: 1-bit codes and factors, document means, held-out rows,
//                       the sample and residual spills, and every rotated row when they fit
//   partition_tokens -> leaf_partition: the hierarchical k-means model and every token's leaf
//   make_index       -> built_index: the inverted lists, the 1-bit index and its identities
//   leaf_order       -> the IVF leaf order (given, or the leaf chain within each parent)
//   document_order   -> the document order (given, or the kNN graph's chain)
//   ivf_tier_image, flat_tier_image -> each tier's whole file in memory
#include <array>
#include <chrono>
#include <memory>
#include <string>
#include <vector>
#include "construction/build_config.hpp"
#include "construction/build_spill.hpp"
#include "construction/hkm_pass.hpp"
#include "construction/raw_reader.hpp"
#include "core/aligned_allocator.hpp"
#include "core/rabitq/rotator_base.hpp"
#include "io/bulk_read.hpp"
#include "search/one_bit_index.hpp"

namespace mars::construction {
using build_clock = std::chrono::steady_clock;
double seconds_since(build_clock::time_point t);

// Per-stage records for the manifest: seconds, memory after the stage, and the stage's report,
// each also printed as a [mars_build] line.
class stage_records {
public:
    void add(const std::string& name, double seconds, const std::string& report = "");
    std::string json() const;

private:
    std::vector<std::string> items_;
};

// Current and peak resident memory in GiB (VmRSS, VmHWM).
std::pair<double, double> memory_gib();

// The corpus's shape: document lengths, each document's first token, and the dimensions.
struct corpus {
    std::vector<int> document_lengths;
    std::vector<size_t> document_offsets;            // documents + 1 token offsets
    size_t num_tokens = 0, dim = 0, padded_dim = 0;  // padded_dim: dim padded to a multiple of 64
    size_t documents() const { return document_lengths.size(); }
    size_t code_bytes() const { return padded_dim / 8; }
    size_t record_bytes() const {
        return padded_dim + 4;
    }  // an 8-bit residual record: codes, scale
};
// Reads the document lengths and checks them against the raw file's rows.
corpus load_corpus(const std::string& doclens_path, const raw_file& raw);
// The build's rotation (seeded FHT-Kac).
std::unique_ptr<rabitq::Rotator<float>> make_rotator(const corpus& input, uint64_t seed);

// Token rows per streamed chunk of the raw pass and of a reread assignment: whole 8 MiB pieces of
// the residual spill (2^21 records of 132 bytes for 128 dimensions).
constexpr size_t kChunkRows = size_t(1) << 21;

// The raw pass's output.
struct encoded_corpus {
    aligned_vector_64<char> codes;  // n x dim / 8: each token's 1-bit code
    std::vector<float> factors;     // n: each token's factor
    std::vector<float> means;  // documents x 128 unit means, when the document order is computed
    row_sample rows;           // the held-out rows (rows.held) and the counts
    std::unique_ptr<sample_spill> sample;
    std::unique_ptr<residual_spill> residual;  // finished: readable by token
    io::byte_buffer
        rotated;         // n x dim rotated rows when the assignment runs from memory, else empty
    std::string report;  // the raw_pass stage's JSON report
};

// Reads the raw embeddings once, streamed: rotates every token, encodes its 1-bit code and factor
// and its 8-bit residual record (spilled to the drives in token order), adds it to its document's
// unit mean when `means` (the kNN graph's start), and keeps the training sample (spilled), the
// held-out rows and, when they fit in 45% of the available memory, every rotated row.
encoded_corpus raw_pass(const raw_file& raw,
                        const corpus& input,
                        const rabitq::Rotator<float>& rotator,
                        const build_config& config,
                        const build_place& place,
                        bool means);

// The partition: the hierarchical k-means model's leaf and coarse centroids, each leaf's parent,
// and every token's leaf.
struct leaf_partition {
    std::vector<uint32_t> labels;  // n: each token's leaf
    std::vector<float> leaves, coarse;
    std::vector<uint32_t> leaf_parent;
    std::string report;  // the manifest's "partition" JSON
    size_t leaf_count() const { return leaf_parent.size(); }
};

// Trains the hierarchical k-means on the spilled sample (then removes the sample spill), reports
// it on the held-out rows (then frees them), and assigns every token: from the rotated rows when
// the raw pass kept them (then frees them), else by reading the raw rows again. Records the
// hkm_train, holdout and hkm_assign stages.
leaf_partition partition_tokens(encoded_corpus& encoded,
                                const raw_file& raw,
                                const rabitq::Rotator<float>& rotator,
                                const corpus& input,
                                const build_config& config,
                                const build_place& place,
                                stage_records& stages);

// The 1-bit index (codes and factors moved in from the raw pass) with its identities.
struct built_index {
    mars::one_bit_index index;
    std::array<uint64_t, 7> identity{};  // search::index_identity
    uint64_t ivf_identity = 0;           // storage::ivf_fingerprint
    std::string sizes;                   // partition sizes JSON
};
// Builds the inverted lists from `labels` (then frees them) and the index.
built_index make_index(encoded_corpus& encoded,
                       std::vector<uint32_t>& labels,
                       const corpus& input,
                       size_t leaves,
                       uint64_t seed);

// The IVF leaf order: config.ivf_order's file, or the leaf chain within each parent.
std::vector<uint32_t> leaf_order(const build_config& config,
                                 const leaf_partition& partition,
                                 size_t dim);
// The document order: config.doc_order's file, or the chain over the documents' kNN graph (built
// from the 1-bit codes and the unit means, which it consumes). Records the knn_graph and doc_order
// stages when it computes them; `chain_report` is the chain's JSON (null when given).
std::vector<uint32_t> document_order(const build_config& config,
                                     const corpus& input,
                                     const built_index& index,
                                     std::vector<float>&& means,
                                     stage_records& stages);

// The tiers' layouts (search/stages/doc_filter/flat_store.hpp, storage/persisted_ivf.hpp): flat
// records of 8-token blocks of sign codes, a record of up to a page never crossing a page
// boundary; IVF leaves each in the fewest 4 KiB pages; no factors in either.
constexpr const char* kFlatLayout = "8-aligned-nofactor";
constexpr const char* kIvfLayout = "leaf-ordered-aligned-nofactor";

// The IVF tier's file, leaves in `order`.
io::byte_buffer ivf_tier_image(const built_index& index, const std::vector<uint32_t>& order);
// The flat tier's file, documents in `order`.
io::byte_buffer flat_tier_image(const built_index& index, const std::vector<uint32_t>& order);
}  // namespace mars::construction
