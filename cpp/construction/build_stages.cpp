// The stages of mars_build (construction/build_stages.hpp).
#include "construction/build_stages.hpp"
#include <fmt/format.h>
#include <omp.h>
#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include "construction/knn_graph.hpp"
#include "construction/packed_ivf.hpp"
#include "construction/placement_order.hpp"
#include "core/io.hpp"
#include "core/json.hpp"
#include "core/log.hpp"
#include "core/quantization.hpp"
#include "core/rabitq/rotator.hpp"
#include "exec/team.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "storage/persisted_ivf.hpp"

namespace fs = std::filesystem;
using namespace fmt::literals;

namespace mars::construction {
namespace {
uint64_t available_bytes() {
    std::ifstream meminfo("/proc/meminfo");
    for (std::string line; std::getline(meminfo, line);)
        if (line.rfind("MemAvailable:", 0) == 0)
            return uint64_t(std::stod(line.substr(13))) * 1024;
    return 0;
}

template <class T>
std::vector<T> read_vector(const std::string& path) {
    std::vector<T> v(fs::file_size(path) / sizeof(T));
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(T)));
    if (!in)
        throw std::runtime_error("cannot read " + path);
    return v;
}

// Frees a vector's storage. `v = {}` would keep the capacity, since it assigns an empty
// initializer list.
template <class T>
void release(std::vector<T>& v) {
    std::vector<T>().swap(v);
}
}  // namespace

double seconds_since(build_clock::time_point t) {
    return std::chrono::duration<double>(build_clock::now() - t).count();
}

std::pair<double, double> memory_gib() {
    std::ifstream meminfo("/proc/self/status");
    double rss = 0, hwm = 0;
    for (std::string line; std::getline(meminfo, line);) {
        if (line.rfind("VmRSS:", 0) == 0)
            rss = std::stod(line.substr(6)) / 1048576.0;
        if (line.rfind("VmHWM:", 0) == 0)
            hwm = std::stod(line.substr(6)) / 1048576.0;
    }
    return {rss, hwm};
}

void stage_records::add(const std::string& name, double seconds, const std::string& report) {
    const auto [rss, hwm] = memory_gib();
    items_.push_back(fmt::format(
        "{stage}: {{\"seconds\": {seconds:g}, \"rss_gib\": {rss:g}, \"peak_gib\": {peak:g}"
        "{report}}}",
        "stage"_a = json::quote(name),
        "seconds"_a = seconds,
        "rss"_a = rss,
        "peak"_a = hwm,
        "report"_a = report.empty() ? std::string() : ", \"report\": " + report));
    log_progress("[mars_build] {stage}: {seconds:g} s, rss {rss:g} GiB, peak {peak:g} GiB",
                 "stage"_a = name,
                 "seconds"_a = seconds,
                 "rss"_a = rss,
                 "peak"_a = hwm);
}

std::string stage_records::json() const {
    std::string out = "{";
    for (size_t i = 0; i < items_.size(); ++i)
        out += (i ? ",\n    " : "\n    ") + items_[i];
    return out + "\n  }";
}

corpus load_corpus(const std::string& doclens_path, const raw_file& raw) {
    corpus input;
    input.document_lengths = load_doclens(doclens_path);
    input.document_offsets.assign(input.documents() + 1, 0);
    for (size_t i = 0; i < input.documents(); ++i)
        input.document_offsets[i + 1] =
            input.document_offsets[i] + size_t(input.document_lengths[i]);
    input.num_tokens = raw.n();
    input.dim = raw.d();
    input.padded_dim = (input.dim + 63) / 64 * 64;
    return input;
}

std::unique_ptr<rabitq::Rotator<float>> make_rotator(const corpus& input, uint64_t seed) {
    return std::unique_ptr<rabitq::Rotator<float>>(rabitq::choose_rotator_with_seed<float>(
        input.dim, rabitq::RotatorType::FhtKacRotator, input.padded_dim, seed));
}

encoded_corpus raw_pass(const raw_file& raw,
                        const corpus& input,
                        const rabitq::Rotator<float>& rot,
                        const build_config& config,
                        const build_place& place,
                        bool need_means) {
    const auto t = build_clock::now();
    const size_t n = input.num_tokens, d = input.dim, dim = input.padded_dim,
                 docs = input.documents();
    const size_t record_bytes = input.record_bytes();
    const auto& doc_first = input.document_offsets;
    encoded_corpus encoded;
    encoded.codes.resize(n * input.code_bytes());
    encoded.factors.resize(n);
    encoded.means.assign(need_means ? docs * input.dim : 0, 0.f);
    const bool assign_from_memory =
        double(uint64_t(n) * dim * 4) < 0.45 * double(available_bytes());
    if (assign_from_memory)
        encoded.rotated = io::byte_buffer(uint64_t(n) * dim * 4);
    encoded.residual = std::make_unique<residual_spill>(place, record_bytes, kChunkRows);
    const auto sampler = make_row_sampler(n, config.sample, config.holdout, config.hkm.seed);
    {
        size_t expected = 0;
#pragma omp parallel for reduction(+ : expected)
        for (size_t r = 0; r < n; ++r)
            expected += sampler.take(r) ? 1 : 0;
        encoded.sample = std::make_unique<sample_spill>(
            place,
            dim,
            expected,
            std::min(expected, config.hkm.parents * config.hkm.coarse_points));
    }
    auto& rows = encoded.rows;
    rows.held.reserve(size_t(double(n) * sampler.hold_rate * 1.1 + 1024) * dim);
    std::vector<float> chunk_rotated;
    double rotate_s = 0, encode_s = 0, sample_s = 0, means_s = 0;
    std::exception_ptr failure;
    stream(raw, kChunkRows, [&](size_t first, size_t count, const float* raw_rows) {
        auto lap = build_clock::now();
        float* rot_rows = nullptr;
        if (assign_from_memory) {
            rot_rows = reinterpret_cast<float*>(encoded.rotated.data()) + first * dim;
        } else {
            chunk_rotated.resize(count * dim);
            rot_rows = chunk_rotated.data();
        }
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < count; ++i)
            rot.rotate(raw_rows + i * d, rot_rows + i * dim);
        rotate_s += seconds_since(lap);
        lap = build_clock::now();
        {
            auto* words = reinterpret_cast<uint64_t*>(encoded.codes.data());
            // Token t's residual record at spill buffer + (t - first) * record bytes.
            uint8_t* records = encoded.residual->buffer(first);
#pragma omp parallel for schedule(static)
            for (size_t i = 0; i < count; ++i) {
                try {
                    const size_t token = first + i;
                    const float* row = rot_rows + i * dim;
                    uint64_t* code = words + token * (dim / 64);
                    encode_one_bit(row, dim, code, &encoded.factors[token]);
                    search::encode_residual_record(row,
                                                   dim,
                                                   reinterpret_cast<const uint8_t*>(code),
                                                   8,
                                                   scale_search::kGrid,
                                                   records + i * record_bytes);
                } catch (...) {
#pragma omp critical(onepass_encode)
                    if (!failure)
                        failure = std::current_exception();
                }
            }
            if (failure)
                std::rethrow_exception(failure);
            encoded.residual->write(first, count);
        }
        encode_s += seconds_since(lap);
        lap = build_clock::now();
        {  // the rows sample_rows would choose, in row order
            std::vector<uint32_t> picked, kept;
            for (size_t i = 0; i < count; ++i) {
                if (sampler.take(first + i))
                    picked.push_back(uint32_t(i));
                else if (sampler.hold(first + i))
                    kept.push_back(uint32_t(i));
            }
            encoded.sample->append(rot_rows, picked.data(), picked.size());
            const size_t base = rows.held.size();
            rows.held.resize(base + kept.size() * dim);
#pragma omp parallel for schedule(static)
            for (size_t j = 0; j < kept.size(); ++j)
                std::memcpy(
                    rows.held.data() + base + j * dim, rot_rows + size_t(kept[j]) * dim, dim * 4);
        }
        sample_s += seconds_since(lap);
        lap = build_clock::now();
        if (need_means) {  // the documents overlapping the chunk, tokens added in order
            const size_t last = first + count;
            const size_t d0 = size_t(std::upper_bound(doc_first.begin(), doc_first.end(), first) -
                                     doc_first.begin()) -
                              1;
            const size_t d1 =
                size_t(std::lower_bound(doc_first.begin(), doc_first.end(), last) -
                       doc_first.begin());  // the first document starting at or after `last`
#pragma omp parallel for schedule(dynamic, 256)
            for (size_t doc = d0; doc < std::min(d1, docs); ++doc) {
                const size_t t0 = std::max(doc_first[doc], first),
                             t1 = std::min(doc_first[doc + 1], last);
                float* m = encoded.means.data() + doc * d;
                for (size_t tok = t0; tok < t1; ++tok)
                    add_unit_token(raw_rows + (tok - first) * d, m, d);
                if (doc_first[doc + 1] <= last)
                    finish_unit_mean(m, d);
            }
        }
        means_s += seconds_since(lap);
    });
    encoded.residual->finish();
    encoded.sample->finish();
    rows.sampled = encoded.sample->total();
    rows.held_rows = rows.held.size() / dim;
    const double pass_s = seconds_since(t);
    encoded.report = fmt::format(
        "{{\"raw_bytes\": {raw_bytes}, \"read_gb_per_s\": {read_gb_per_s:g}, "
        "\"rotate\": {rotate:g}, \"encode\": {encode:g}, \"sample\": {sample:g}, "
        "\"means\": {means:g}, \"read_wait\": {read_wait:g}, "
        "\"sampled\": {sampled}, \"held\": {held}, "
        "\"rotated_in_memory\": {rotated_in_memory}}}",
        "raw_bytes"_a = 8 + n * d * 4,
        "read_gb_per_s"_a = double(n * d * 4) / pass_s / 1e9,
        "rotate"_a = rotate_s,
        "encode"_a = encode_s,
        "sample"_a = sample_s,
        "means"_a = means_s,
        "read_wait"_a = pass_s - rotate_s - encode_s - sample_s - means_s,
        "sampled"_a = rows.sampled,
        "held"_a = rows.held_rows,
        "rotated_in_memory"_a = assign_from_memory ? "true" : "false");
    return encoded;
}

leaf_partition partition_tokens(encoded_corpus& encoded,
                                const raw_file& raw,
                                const rabitq::Rotator<float>& rot,
                                const corpus& input,
                                const build_config& config,
                                const build_place& place,
                                stage_records& stages) {
    const size_t n = input.num_tokens, dim = input.padded_dim;
    auto t = build_clock::now();
    hkm_timing timing;
    const auto model = train_hkm(encoded.sample->sample(), dim, config.hkm, &timing);
    encoded.sample.reset();
    place.remove(sample_spill::relative);
    place.remove(sample_spill::sorted_relative);
    const double train_s = seconds_since(t);
    stages.add("hkm_train", train_s);
    auto lap = build_clock::now();
    const std::string holdout = holdout_report(model, encoded.rows, dim, config.hkm.kind, true);
    release(encoded.rows.held);
    stages.add("holdout", seconds_since(lap));
    lap = build_clock::now();
    leaf_partition partition;
    partition.labels.resize(n);
    double token_mse = 0;
    std::string breakdown;
    if (encoded.rotated.size()) {
        assign_profile phases;
        const size_t chunk = kChunkRows;
        std::unique_ptr<uint16_t[]> bf16(
            kernels::nearest::uses_bf16(config.hkm.kind) ? new uint16_t[chunk * dim] : nullptr);
        std::vector<float> score;
        const float* all = reinterpret_cast<const float*>(encoded.rotated.data());
        for (size_t first = 0; first < n; first += chunk) {
            const size_t count = std::min(chunk, n - first);
            const row_block block(all + first * dim, count, dim, config.hkm.kind, bf16.get());
            score.resize(count);
            assign(model,
                   block,
                   config.hkm.probes,
                   partition.labels.data() + first,
                   score.data(),
                   &phases);
            double s = 0;
#pragma omp parallel for reduction(+ : s)
            for (size_t i = 0; i < count; ++i) {
                double q = 0;
                for (size_t k = 0; k < dim; ++k)
                    q += double(all[(first + i) * dim + k]) * all[(first + i) * dim + k];
                s += q + score[i];
            }
            token_mse += s;
        }
        token_mse /= double(n);
        breakdown = fmt::format(
            R"({{"coarse":{coarse:g},"group":{group:g},"leaf":{leaf:g},"select":{select:g}}})",
            "coarse"_a = phases.coarse_seconds,
            "group"_a = phases.group_seconds,
            "leaf"_a = phases.leaf_seconds,
            "select"_a = phases.select_seconds);
    } else {
        auto assigned = assign_tokens(raw, rot, dim, model, config.hkm, {}, kChunkRows);
        partition.labels = std::move(assigned.label);
        token_mse = assigned.token_mse;
        breakdown = assigned.breakdown;
    }
    encoded.rotated = io::byte_buffer();
    const double assign_s = seconds_since(lap);
    stages.add("hkm_assign", assign_s);
    partition.leaves = model.leaves;
    partition.coarse = model.coarse;
    partition.leaf_parent = model.leaf_parent;
    partition.report = fmt::format(
        "{{\"sample\": {sample}, \"parents\": {parents}, \"leaves\": {leaves}, "
        "\"backend\": {backend}, \"coarse_rescore\": {coarse_rescore}, "
        "\"seconds\": {{\"coarse\": {coarse_s:g}, \"split\": {split_s:g}, "
        "\"leaves\": {leaf_s:g}, \"train\": {train_s:g}, \"assign\": {assign_s:g}}}, "
        "\"sample_mse\": {{\"coarse\": {coarse_mse:g}, \"leaf\": {leaf_mse:g}}}, "
        "\"token_mse\": {token_mse:g}, \"holdout\": {holdout}, "
        "\"assign_breakdown\": {breakdown}}}",
        "sample"_a = encoded.rows.sampled,
        "parents"_a = model.parents(),
        "leaves"_a = model.leaf_count(),
        "backend"_a = json::quote(kernels::nearest::name(config.hkm.kind)),
        "coarse_rescore"_a = config.hkm.coarse_rescore,
        "coarse_s"_a = timing.coarse_seconds,
        "split_s"_a = timing.split_seconds,
        "leaf_s"_a = timing.leaf_seconds,
        "train_s"_a = train_s,
        "assign_s"_a = assign_s,
        "coarse_mse"_a = model.coarse_objective,
        "leaf_mse"_a = model.leaf_objective,
        "token_mse"_a = token_mse,
        "holdout"_a = holdout,
        "breakdown"_a = breakdown);
    return partition;
}

built_index make_index(encoded_corpus& encoded,
                       std::vector<uint32_t>& labels,
                       const corpus& input,
                       size_t leaves,
                       uint64_t seed) {
    auto lists = build_inverted_lists(labels, leaves);
    release(labels);
    const size_t num_tokens = encoded.factors.size();
    if (encoded.codes.size() != num_tokens * input.padded_dim / 8 ||
        lists.tokens.size() != num_tokens || !leaves || lists.leaf_offsets.size() != leaves + 1 ||
        lists.leaf_offsets.back() != num_tokens)
        throw std::invalid_argument("in-memory index: codes, factors and inverted lists disagree");
    built_index out{mars::one_bit_index(
        num_tokens,
        leaves,
        mars::rotation(
            std::unique_ptr<rabitq::Rotator<float>>(rabitq::choose_rotator_with_seed<float>(
                input.dim, rabitq::RotatorType::FhtKacRotator, input.padded_dim, seed))))};
    out.sizes = partition_sizes_json(lists.leaf_offsets);
    out.index.codes = std::move(encoded.codes);
    out.index.factors = std::move(encoded.factors);
    out.index.inverted_lists = std::move(lists.tokens);
    out.index.leaf_offsets = std::move(lists.leaf_offsets);
    out.index.set_document_lengths(input.document_lengths);
    {
        // The identity hashes run on an exec team (they also check an index as it opens) of the
        // build's thread count.
        const exec::team hashing(size_t(std::max(1, omp_get_max_threads())));
        out.identity = search::index_identity(out.index, hashing);
        out.ivf_identity = storage::ivf_fingerprint(out.index, hashing);
    }
    return out;
}

std::vector<uint32_t> leaf_order(const build_config& config,
                                 const leaf_partition& partition,
                                 size_t dim) {
    std::vector<uint32_t> order = config.ivf_order.empty()
                                      ? ivf_leaf_chain(partition.leaves.data(),
                                                       partition.leaf_parent.data(),
                                                       partition.leaf_count(),
                                                       dim)
                                      : read_vector<uint32_t>(config.ivf_order);
    if (order.size() != partition.leaf_count())
        throw std::invalid_argument("the IVF order must list every leaf");
    return order;
}

std::vector<uint32_t> document_order(const build_config& config,
                                     const corpus& input,
                                     const built_index& index,
                                     std::vector<float>&& means,
                                     stage_records& stages) {
    if (!config.doc_order.empty())
        return read_vector<uint32_t>(config.doc_order);
    auto t = build_clock::now();
    auto graph = build_knn_graph(input.document_lengths,
                                 input.dim,
                                 input.padded_dim,
                                 reinterpret_cast<const uint8_t*>(index.index.codes.data()),
                                 index.index.factors.data(),
                                 std::move(means),
                                 {});
    stages.add("knn_graph", seconds_since(t), graph.log);
    t = build_clock::now();
    chain_stats st;
    auto order = chain_order(
        graph.graph.data(), graph.docs, graph.k, 16, graph.cand.data(), graph.cand_width, 1, &st);
    stages.add("doc_order", seconds_since(t), st.json());
    return order;
}

io::byte_buffer ivf_tier_image(const built_index& index, const std::vector<uint32_t>& order) {
    return storage::persisted_ivf_image(packed_ivf_source(index.index, index.ivf_identity), order);
}

io::byte_buffer flat_tier_image(const built_index& index, const std::vector<uint32_t>& order) {
    return search::flat_image(index.index, order, index.identity, index.ivf_identity);
}
}  // namespace mars::construction
