#include "construction/hkm_pass.hpp"
#include <fmt/format.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include "core/log.hpp"

using namespace fmt::literals;

namespace mars::construction {
namespace {
using clock_type = std::chrono::steady_clock;

double since(clock_type::time_point t) {
    return std::chrono::duration<double>(clock_type::now() - t).count();
}

uint64_t mix(uint64_t x) {  // splitmix64
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

void rotate_rows(const rabitq::Rotator<float>& rot,
                 const float* in,
                 size_t count,
                 size_t d,
                 size_t padded,
                 float* out) {
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < count; ++i)
        rot.rotate(in + i * d, out + i * padded);
}
}  // namespace

bool row_sampler::take(size_t row) const {
    return double(mix(seed ^ (row * 2 + 0)) >> 11) * 0x1p-53 < rate;
}

bool row_sampler::hold(size_t row) const {
    return !take(row) && double(mix(seed ^ (row * 2 + 1)) >> 11) * 0x1p-53 < hold_rate;
}

row_sampler make_row_sampler(size_t n, size_t sample, size_t holdout, uint64_t seed) {
    return {seed, std::min(1.0, double(sample) / double(n)), double(holdout) / double(n)};
}

row_sample sample_rows(const raw_file& raw,
                       const rabitq::Rotator<float>& rot,
                       size_t dim,
                       size_t sample_rows_wanted,
                       size_t holdout,
                       uint64_t seed) {
    const auto t = clock_type::now();
    const size_t n = raw.n(), d = raw.d();
    const auto sampler = make_row_sampler(n, sample_rows_wanted, holdout, seed);
    const double rate = sampler.rate, hold_rate = sampler.hold_rate;
    const auto take = [&](size_t row) {
        return sampler.take(row);
    };
    const auto hold = [&](size_t row) {
        return sampler.hold(row);
    };
    row_sample out;
    out.sample.reserve(size_t(double(n) * rate * 1.01 + 1024) * dim);
    out.held.reserve(size_t(double(n) * hold_rate * 1.1 + 1024) * dim);
    stream(raw, size_t(1) << 20, [&](size_t first, size_t count, const float* rows) {
        std::vector<uint32_t> picked, kept;
        for (size_t i = 0; i < count; ++i) {
            if (take(first + i))
                picked.push_back(uint32_t(i));
            else if (hold(first + i))
                kept.push_back(uint32_t(i));
        }
        // Plain variables, not a structured binding: clang cannot use a binding inside an OpenMP
        // region (clang 23 rejects it, clang 18 crashes).
        for (const auto& job : {std::pair{&picked, &out.sample}, std::pair{&kept, &out.held}}) {
            auto* const list = job.first;
            auto* const dst = job.second;
            const size_t base = dst->size();
            dst->resize(base + list->size() * dim);
#pragma omp parallel for schedule(static)
            for (size_t j = 0; j < list->size(); ++j)
                rot.rotate(rows + size_t((*list)[j]) * d, dst->data() + base + j * dim);
        }
    });
    out.sampled = out.sample.size() / dim;
    out.held_rows = out.held.size() / dim;
    out.seconds = since(t);
    return out;
}

std::string holdout_report(const hkm_model& model,
                           const row_sample& sample,
                           size_t dim,
                           nearest_backend kind,
                           bool fp32_reference) {
    const size_t held_rows = sample.held_rows;
    if (!held_rows)
        return "null";  // the sample took every row
    auto t = clock_type::now();
    const row_block rows(sample.held.data(), held_rows, dim, kind);
    std::vector<uint32_t> exact(held_rows), got(held_rows);
    std::vector<float> exact_score(held_rows), got_score(held_rows);
    assign_exact(model, rows, exact.data(), exact_score.data());
    const double exact_s = since(t);
    std::vector<double> norm(held_rows);
    double exact_mse = 0;
    for (size_t i = 0; i < held_rows; ++i) {
        for (size_t k = 0; k < dim; ++k)
            norm[i] += double(sample.held[i * dim + k]) * sample.held[i * dim + k];
        exact_mse += norm[i] + exact_score[i];
    }
    exact_mse /= double(held_rows);
    // The exhaustive fp32 assignment (fp32 GEMM over every leaf), when the back end rounds to bf16.
    const bool fp32_ref = fp32_reference && kernels::nearest::uses_bf16(kind);
    std::vector<uint32_t> exact32(fp32_ref ? held_rows : 0);
    std::vector<float> exact32_score(exact32.size());
    double exact32_mse = 0, exact32_s = 0;
    if (fp32_ref) {
        t = clock_type::now();
        const row_block rows32(sample.held.data(), held_rows, dim, nearest_backend::kFp32);
        assign_exact(model, rows32, nearest_backend::kFp32, exact32.data(), exact32_score.data());
        exact32_s = since(t);
        for (size_t i = 0; i < held_rows; ++i)
            exact32_mse += norm[i] + exact32_score[i];
        exact32_mse /= double(held_rows);
    }
    // A row's squared distance to a leaf in double: scores of different back ends do not compare.
    auto distance = [&](size_t i, uint32_t leaf) {
        double q = 0;
        for (size_t k = 0; k < dim; ++k) {
            const double v =
                double(sample.held[i * dim + k]) - model.leaves[size_t(leaf) * dim + k];
            q += v * v;
        }
        return q;
    };
    double exact32_true = 0;
    if (fp32_ref) {
        for (size_t i = 0; i < held_rows; ++i)
            exact32_true += distance(i, exact32[i]);
        exact32_true /= double(held_rows);
    }
    std::string json =
        fmt::format(R"({{"rows":{rows},"exact_seconds":{seconds:g},"exact_mse":{mse:g})",
                    "rows"_a = held_rows,
                    "seconds"_a = exact_s,
                    "mse"_a = exact_mse);
    auto to = std::back_inserter(json);
    if (fp32_ref)
        fmt::format_to(to,
                       R"(,"fp32_exact_seconds":{seconds:g},"fp32_exact_mse":{mse:g})",
                       "seconds"_a = exact32_s,
                       "mse"_a = exact32_true);
    json += R"(,"probes":[)";
    size_t k = 0;
    for (size_t probes : {1, 2, 4, 8, 16, 32}) {
        if (probes > model.parents())
            break;
        t = clock_type::now();
        assign(model, rows, probes, got.data(), got_score.data());
        const double sec = since(t);
        size_t same = 0;
        double mse = 0;
        for (size_t i = 0; i < held_rows; ++i)
            same += got[i] == exact[i], mse += norm[i] + got_score[i];
        mse /= double(held_rows);
        fmt::format_to(to,
                       R"({comma}{{"probes":{probes},"agree":{agree:g},"mse":{mse:g},)"
                       R"("mse_over_exact":{mse_over_exact:g},"seconds":{seconds:g})",
                       "comma"_a = k++ ? "," : "",
                       "probes"_a = probes,
                       "agree"_a = double(same) / double(held_rows),
                       "mse"_a = mse,
                       "mse_over_exact"_a = mse / exact_mse,
                       "seconds"_a = sec);
        std::string line =
            fmt::format("holdout probes {probes}: agree {agree:g} mse/exact {ratio:g}",
                        "probes"_a = probes,
                        "agree"_a = double(same) / double(held_rows),
                        "ratio"_a = mse / exact_mse);
        if (fp32_ref) {  // against the exhaustive fp32 assignment, distances in double
            size_t same32 = 0;
            double true_mse = 0;
            for (size_t i = 0; i < held_rows; ++i)
                same32 += got[i] == exact32[i], true_mse += distance(i, got[i]);
            true_mse /= double(held_rows);
            fmt::format_to(to,
                           R"(,"agree_fp32":{agree:g},"mse_over_fp32_exact":{ratio:g})",
                           "agree"_a = double(same32) / double(held_rows),
                           "ratio"_a = true_mse / exact32_true);
            fmt::format_to(std::back_inserter(line),
                           " agree_fp32 {agree:g} mse/fp32_exact {ratio:g}",
                           "agree"_a = double(same32) / double(held_rows),
                           "ratio"_a = true_mse / exact32_true);
        }
        json += "}";
        log_progress("{line}", "line"_a = line);
    }
    json += "]}";
    return json;
}

assignment assign_tokens(const raw_file& raw,
                         const rabitq::Rotator<float>& rot,
                         size_t dim,
                         const hkm_model& model,
                         const hkm_options& options,
                         const rotated_hook& on_rotated,
                         size_t chunk) {
    const auto t = clock_type::now();
    const size_t n = raw.n(), d = raw.d();
    assignment out;
    out.label.resize(n);
    double total_mse = 0;
    std::vector<float> rotated;
    // The bf16 copy of a chunk's rows, reused by every chunk.
    std::unique_ptr<uint16_t[]> bf16(
        kernels::nearest::uses_bf16(options.kind) ? new uint16_t[chunk * dim] : nullptr);
    assign_profile phases;
    double rotate_s = 0, hook_s = 0, convert_s = 0, mse_s = 0;
    stream(raw, chunk, [&](size_t first, size_t count, const float* rows) {
        auto lap = clock_type::now();
        rotated.resize(count * dim);
        rotate_rows(rot, rows, count, d, dim, rotated.data());
        rotate_s += since(lap);
        if (on_rotated) {
            lap = clock_type::now();
            on_rotated(first, count, rotated.data());
            hook_s += since(lap);
        }
        lap = clock_type::now();
        const row_block block(rotated.data(), count, dim, options.kind, bf16.get());
        convert_s += since(lap);
        std::vector<float> score(count);
        assign(model, block, options.probes, out.label.data() + first, score.data(), &phases);
        lap = clock_type::now();
        double sample = 0;
#pragma omp parallel for reduction(+ : sample)
        for (size_t i = 0; i < count; ++i) {
            double q = 0;
            for (size_t k = 0; k < dim; ++k)
                q += double(rotated[i * dim + k]) * rotated[i * dim + k];
            sample += q + score[i];
        }
        total_mse += sample;
        mse_s += since(lap);
        if ((first / chunk) % 8 == 0)
            log_progress("assigned {rows} / {total}", "rows"_a = first + count, "total"_a = n);
    });
    out.seconds = since(t);
    out.token_mse = total_mse / double(n);
    const double busy = rotate_s + hook_s + convert_s + phases.coarse_seconds +
                        phases.group_seconds + phases.leaf_seconds + phases.select_seconds + mse_s;
    out.breakdown = fmt::format(
        R"({{"rotate":{rotate:g}{encode},"to_bf16":{to_bf16:g},"coarse":{coarse:g},)"
        R"("group":{group:g},"leaf":{leaf:g},"select":{select:g},"mse":{mse:g},)"
        R"("read_wait":{read_wait:g}}})",
        "rotate"_a = rotate_s,
        "encode"_a = on_rotated ? fmt::format(R"(,"encode":{seconds:g})", "seconds"_a = hook_s)
                                : std::string(),
        "to_bf16"_a = convert_s,
        "coarse"_a = phases.coarse_seconds,
        "group"_a = phases.group_seconds,
        "leaf"_a = phases.leaf_seconds,
        "select"_a = phases.select_seconds,
        "mse"_a = mse_s,
        "read_wait"_a = out.seconds - busy);
    return out;
}

inverted_lists build_inverted_lists(const std::vector<uint32_t>& label, size_t leaves) {
    // Parallel counting sort: thread t counts its contiguous token range per
    // leaf, then writes into its own slice of each leaf, after the slices of
    // threads < t, so tokens stay in ascending order within a leaf.
    const size_t n = label.size();
    const size_t threads =
        std::max<size_t>(1, std::min<size_t>(size_t(omp_get_max_threads()), n / (1 << 16) + 1));
    std::vector<std::vector<size_t>> count(threads, std::vector<size_t>(leaves, 0));
    auto range = [&](size_t t) {
        return std::pair{n * t / threads, n * (t + 1) / threads};
    };
#pragma omp parallel for num_threads(int(threads)) schedule(static, 1)
    for (size_t t = 0; t < threads; ++t) {
        const auto [first, last] = range(t);
        for (size_t i = first; i < last; ++i)
            ++count[t][label[i]];
    }
    inverted_lists out;
    out.leaf_offsets.assign(leaves + 1, 0);
    // count[t][l] becomes thread t's first position in leaf l.
    size_t next = 0;
    for (size_t l = 0; l < leaves; ++l) {
        out.leaf_offsets[l] = next;
        for (size_t t = 0; t < threads; ++t) {
            const size_t c = count[t][l];
            count[t][l] = next;
            next += c;
        }
    }
    out.leaf_offsets[leaves] = next;
    out.tokens.resize(n);
#pragma omp parallel for num_threads(int(threads)) schedule(static, 1)
    for (size_t t = 0; t < threads; ++t) {
        const auto [first, last] = range(t);
        auto& cursor = count[t];
        for (size_t i = first; i < last; ++i)
            out.tokens[cursor[label[i]]++] = token_id_t(i);
    }
    return out;
}

std::string partition_sizes_json(const std::vector<size_t>& pos) {
    std::vector<size_t> sample(pos.size() - 1);
    for (size_t i = 0; i + 1 < pos.size(); ++i)
        sample[i] = pos[i + 1] - pos[i];
    double sum = 0, sq = 0;
    size_t empty = 0;
    for (size_t v : sample)
        sum += double(v), sq += double(v) * double(v), empty += v == 0;
    const double mean = sum / double(sample.size());
    const double cv = std::sqrt(std::max(0.0, sq / double(sample.size()) - mean * mean)) / mean;
    std::sort(sample.begin(), sample.end());
    return fmt::format(
        R"({{"min":{min},"p50":{p50},"p99":{p99},"p999":{p999},"max":{max},"mean":{mean:g},)"
        R"("cv":{cv:g},"empty":{empty},"scan_weight":{scan_weight:g}}})",
        "min"_a = sample.front(),
        "p50"_a = sample[sample.size() / 2],
        "p99"_a = sample[size_t(double(sample.size()) * 0.99)],
        "p999"_a = sample[size_t(double(sample.size()) * 0.999)],
        "max"_a = sample.back(),
        "mean"_a = mean,
        "cv"_a = cv,
        "empty"_a = empty,
        "scan_weight"_a = sq / sum);
}
}  // namespace mars::construction
