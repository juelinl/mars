// mars_build's one pass (construction/onepass_build.hpp): the stages of build_stages.hpp in order,
// writing through build_output.hpp.
//
// Stage plan, with each artifact's lifetime (what bounds the peak memory):
//   load_corpus      corpus: document lengths and shape, kept to the end
//   raw_pass         encoded_corpus: codes and factors (n x (dim / 8 + 4) bytes, until the index
//                    takes them), document means (documents x 512 bytes, until the kNN graph takes
//                    them), held-out rows (until the held-out report), every rotated row when they
//                    fit in 45% of the free memory (until the assignment); the training sample and
//                    the 8-bit residual records stream to the drives (spills) instead
//   partition_tokens leaf_partition: every token's leaf (until the inverted lists), the leaf
//                    centroids (until the leaf order), the coarse centroids and leaf parents
//   make_index       built_index: the inverted lists and the 1-bit index, kept to the end
//   small files      rotation, documents, the int8 router (from the centroids)
//   leaf_order, document_order  the two placement orders, kept to the end
//   ivf, flat        each tier's whole image in memory, written in the background; the next image
//                    is laid out only after the previous write settled, so one image is in memory
//   residual planes  streamed window by window from the residual spill (the whole tier is ~3/4 of
//                    the index and is never in memory)
//   publish          every write settled, spills removed, manifest
#include "construction/onepass_build.hpp"
#include <omp.h>
#include <filesystem>
#include <stdexcept>
#include "construction/build_output.hpp"
#include "construction/build_stages.hpp"
#include "core/log.hpp"
#include "storage/bundle.hpp"

using namespace fmt::literals;

namespace mars::construction {
void build_onepass(build_config config,
                   const std::string& out_dir,
                   const std::vector<std::string>& shard_roots,
                   const std::string& command) {
    const auto started = build_clock::now();
    if (config.threads)
        omp_set_num_threads(int(config.threads));
    if (config.data.empty() || config.doclens.empty())
        throw std::invalid_argument("the build needs the embeddings (data) and document lengths");
    if (!shard_roots.empty() && (shard_roots.size() < 2 || shard_roots.size() > 255))
        throw std::invalid_argument("mars_build: give no shard roots or 2..255");
    const build_place place(out_dir, shard_roots, config.stripe_unit);
    bundle_output output(place, config.hash);  // refuses an existing bundle
    stage_records stages;

    const raw_file raw(config.data);
    const corpus input = load_corpus(config.doclens, raw);
    resolve_partition(config, input.num_tokens);
    if (input.document_offsets.back() != input.num_tokens)
        throw std::invalid_argument("document lengths do not sum to the embedding count");
    const auto rot = make_rotator(input, config.rotation_seed);
    log_progress(
        "[mars_build] {tokens} tokens, {documents} documents, dim {dim} (padded {padded}), "
        "{threads} threads, {roots} shard roots",
        "tokens"_a = input.num_tokens,
        "documents"_a = input.documents(),
        "dim"_a = input.dim,
        "padded"_a = input.padded_dim,
        "threads"_a = omp_get_max_threads(),
        "roots"_a = shard_roots.size());
    const bool need_means = config.doc_order.empty();
    if (need_means && input.padded_dim > 128)
        throw std::invalid_argument(
            "mars_build: the kNN graph takes at most 128 dimensions (give doc_order for more)");

    auto t = build_clock::now();
    auto encoded = raw_pass(raw, input, *rot, config, place, need_means);
    stages.add("raw_pass", seconds_since(t), encoded.report);

    auto partition = partition_tokens(encoded, raw, *rot, input, config, place, stages);
    const size_t leaves = partition.leaf_count();

    t = build_clock::now();
    const auto index = make_index(encoded, partition.labels, input, leaves, config.rotation_seed);
    stages.add("index", seconds_since(t), "{\"partition_sizes\": " + index.sizes + "}");

    t = build_clock::now();
    output.write_small_files(input, *rot, config.doclens, partition);
    stages.add("routers", seconds_since(t));

    t = build_clock::now();
    const auto ivf_order = leaf_order(config, partition, input.padded_dim);
    stages.add("ivf_order", seconds_since(t));
    std::vector<float>().swap(partition.leaves);
    const auto doc_order = document_order(config, input, index, std::move(encoded.means), stages);
    storage::check_order(doc_order, input.documents(), "document");
    storage::check_order(ivf_order, leaves, "IVF");
    output.write_orders(config, doc_order, ivf_order);

    // The image is built before it is handed over so that the stage times it.
    t = build_clock::now();
    {
        auto image = ivf_tier_image(index, ivf_order);
        output.start_ivf(std::move(image), seconds_since(t), stages);
    }
    output.settle();  // one tier image in memory at a time
    t = build_clock::now();
    {
        auto image = flat_tier_image(index, doc_order);
        output.start_flat(std::move(image), seconds_since(t), stages);
    }
    output.settle();  // the IVF and flat images are freed before the residual windows
    for (const bool high : {true, false})
        output.write_residual_plane(
            high, *encoded.residual, index, input, doc_order, config.residual_window, stages);
    encoded.residual.reset();
    place.remove(residual_spill::relative);
    output.publish(input, leaves, config, command, partition.report, stages, started);
}
}  // namespace mars::construction
