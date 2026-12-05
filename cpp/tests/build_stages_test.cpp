// The stages of mars_build (construction/build_stages.hpp, build_output.hpp), one at a time. A
// whole build (build_onepass) of synthetic clustered embeddings is the reference: the same stages
// run one by one on the same inputs must give its files byte for byte. The leaf order is computed
// (the leaf chain is deterministic) and must equal the order the whole build stored; the document
// order is the stored one (the kNN graph's NN-descent races between threads, so a computed order
// can differ from build to build). Also checked: each artifact's sizes, and that the spills are
// removed once their stage is done.
#include "construction/build_stages.hpp"
#include <unistd.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "construction/build_output.hpp"
#include "construction/onepass_build.hpp"
#include "core/print.hpp"
namespace fs = std::filesystem;
using namespace mars;
using namespace mars::construction;

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    check(bool(in), "cannot read " + p.string());
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

std::string bytes_of(const io::byte_buffer& b) {
    return std::string(reinterpret_cast<const char*>(b.data()), b.size());
}

template <class T>
std::string bytes_of(const std::vector<T>& v) {
    return std::string(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(T));
}

// raw.bin and doclens.bin: about 6000 tokens around 24 centres in 128 dimensions, in documents of
// 1 to 40 tokens (as onepass_test).
void write_inputs(const fs::path& dir) {
    constexpr int d = 128, centres = 24, tokens = 6000;
    std::mt19937_64 rng(3);
    std::normal_distribution<float> normal(0.f, 1.f);
    std::vector<int> lens;
    int n = 0;
    while (n < tokens) {
        const int len = std::min(1 + int(rng() % 40), tokens - n);
        lens.push_back(len);
        n += len;
    }
    std::vector<float> centre(centres * d), data(size_t(n) * d);
    for (auto& x : centre)
        x = normal(rng);
    for (int t = 0; t < n; ++t) {
        const int c = int(rng() % centres);
        for (int j = 0; j < d; ++j)
            data[size_t(t) * d + j] = centre[c * d + j] + 0.3f * normal(rng);
    }
    std::ofstream raw(dir / "raw.bin", std::ios::binary);
    raw.write(reinterpret_cast<const char*>(&n), 4).write(reinterpret_cast<const char*>(&d), 4);
    raw.write(reinterpret_cast<const char*>(data.data()),
              std::streamsize(data.size() * sizeof(float)));
    std::ofstream doclens(dir / "doclens.bin", std::ios::binary);
    const int docs = int(lens.size());
    doclens.write(reinterpret_cast<const char*>(&docs), 4);
    doclens.write(reinterpret_cast<const char*>(lens.data()),
                  std::streamsize(lens.size() * sizeof(int)));
}
}  // namespace

int main() {
    const fs::path dir =
        fs::temp_directory_path() / ("build_stages_test_" + std::to_string(getpid()));
    try {
        fs::create_directories(dir);
        write_inputs(dir);
        auto config = [&](const std::string& extra) {
            auto c = parse_build_config(
                "{\"data\": \"raw.bin\", \"doclens\": \"doclens.bin\", \"partition\": {\"sample\": "
                "6000, \"holdout\": 300, \"parents\": 6, \"leaves\": 40, \"coarse_points\": 64, "
                "\"backend\": \"fp32\"}, \"threads\": 4, \"stripe_unit\": 8192" +
                    extra + "}",
                dir.string());
            c.residual_window = 16384;  // many windows per plane, documents across window edges
            return c;
        };
        const fs::path whole = dir / "whole";
        build_onepass(config(""), whole.string(), {}, "build_stages_test");
        const fs::path doc_order_file = whole / "orders/doc.chain.u32",
                       ivf_order_file = whole / "orders/ivf.chain.u32";
        check(fs::exists(doc_order_file) && fs::exists(ivf_order_file), "whole build's orders");

        // The stages one at a time, at the whole build's document order.
        auto b = config(", \"doc_order\": \"" + doc_order_file.string() + "\"");
        const build_place place((dir / "staged").string(), {}, b.stripe_unit);
        bundle_output output(place, b.hash);
        stage_records stages;
        const raw_file raw(b.data);
        const corpus c = load_corpus(b.doclens, raw);
        resolve_partition(b, c.num_tokens);
        check(c.num_tokens == raw.n() && c.document_offsets.back() == c.num_tokens &&
                  c.padded_dim == 128,
              "corpus shape");
        const auto rot = make_rotator(c, b.rotation_seed);

        auto encoded = raw_pass(raw, c, *rot, b, place, false);
        check(encoded.codes.size() == c.num_tokens * c.code_bytes() &&
                  encoded.factors.size() == c.num_tokens,
              "raw pass: codes and factors");
        check(encoded.means.empty(), "raw pass: no means for a given document order");
        check(encoded.sample && encoded.sample->total() == encoded.rows.sampled &&
                  encoded.rows.held.size() == encoded.rows.held_rows * c.padded_dim,
              "raw pass: sample and held-out rows");
        check(fs::exists(place.path(sample_spill::relative)) &&
                  fs::exists(place.path(residual_spill::relative)),
              "raw pass: spills on disk");

        auto partition = partition_tokens(encoded, raw, *rot, c, b, place, stages);
        check(partition.labels.size() == c.num_tokens && partition.leaf_count() == 40 &&
                  partition.leaves.size() == 40 * c.padded_dim,
              "partition: labels and centroids");
        check(!encoded.sample && !fs::exists(place.path(sample_spill::relative)) &&
                  !fs::exists(place.path(sample_spill::sorted_relative)),
              "partition: the sample spill is removed");
        check(encoded.rows.held.capacity() == 0 && encoded.rotated.size() == 0,
              "partition: held-out and rotated rows freed");

        const auto index =
            make_index(encoded, partition.labels, c, partition.leaf_count(), b.rotation_seed);
        check(partition.labels.capacity() == 0 && encoded.codes.empty(),
              "index: labels freed, codes moved in");

        const auto ivf_order = leaf_order(b, partition, c.padded_dim);
        check(bytes_of(ivf_order) == slurp(ivf_order_file),
              "leaf order: equals the whole build's chain");
        const auto doc_order = document_order(b, c, index, std::move(encoded.means), stages);
        check(bytes_of(doc_order) == slurp(doc_order_file), "document order: the given order");

        check(bytes_of(ivf_tier_image(index, ivf_order)) ==
                  slurp(whole / ("base/ivf/1bit." + std::string(kIvfLayout) + ".bin")),
              "IVF tier image differs from the whole build's");
        check(bytes_of(flat_tier_image(index, doc_order)) ==
                  slurp(whole / ("base/flat/1bit." + std::string(kFlatLayout) + "-ordered.bin")),
              "flat tier image differs from the whole build's");

        output.write_small_files(c, *rot, b.doclens, partition);
        for (const char* f : {"rotation.bin", "documents.bin", "router/leaves.sq8.bin"})
            check(slurp(place.out / f) == slurp(whole / f),
                  std::string("small file differs: ") + f);
        for (const bool high : {true, false}) {
            output.write_residual_plane(
                high, *encoded.residual, index, c, doc_order, b.residual_window, stages);
            const std::string f =
                std::string("base/residual/8bit-") + (high ? "hi" : "lo") + ".grouped-ordered.bin";
            check(slurp(place.out / f) == slurp(whole / f), "residual plane differs: " + f);
        }
        encoded.residual.reset();
        place.remove(residual_spill::relative);
        check(!fs::exists(place.out / "spill"), "the residual spill and its directory are removed");

        fs::remove_all(dir);
        print_line(
            "PASS build stages: raw pass, partition, index, leaf and document orders, IVF and flat "
            "images, small files and residual planes equal the whole build byte for byte");
    } catch (const std::exception& e) {
        std::error_code ec;
        fs::remove_all(dir, ec);
        print_stderr("build_stages_test: {error}", fmt::arg("error", e.what()));
        return 1;
    }
}
