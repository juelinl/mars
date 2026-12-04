#include "construction/onepass_build.hpp"
#include <fcntl.h>
#include <fmt/format.h>
#include <fmt/ranges.h>
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include "construction/hkm_pass.hpp"
#include "construction/ivf_lookup_build.hpp"
#include "construction/packed_ivf.hpp"
#include "construction/placement_order.hpp"
#include "construction/raw_reader.hpp"
#include "core/doc_format.hpp"
#include "core/io.hpp"
#include "core/json.hpp"
#include "core/print.hpp"
#include "core/quantization.hpp"
#include "io/bulk_read.hpp"
#include "io/striped_file.hpp"
#include "search/index.hpp"
#include "search/stages/doc_filter/flat_store.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "search/stages/routing/ivf_router_builder.hpp"
#include "search/stages/routing/rabitq_ivf_builder.hpp"
#include "storage/bundle.hpp"
#include "storage/persisted_ivf.hpp"
namespace fs = std::filesystem;
using namespace fmt::literals;

namespace mars::construction {
namespace {
using clock_type = std::chrono::steady_clock;

double since(clock_type::time_point t) {
    return std::chrono::duration<double>(clock_type::now() - t).count();
}

// Current and peak resident memory in GiB (VmRSS, VmHWM), and MemAvailable in bytes.
std::pair<double, double> memory_gib() {
    std::ifstream f("/proc/self/status");
    double rss = 0, hwm = 0;
    for (std::string line; std::getline(f, line);) {
        if (line.rfind("VmRSS:", 0) == 0)
            rss = std::stod(line.substr(6)) / 1048576.0;
        if (line.rfind("VmHWM:", 0) == 0)
            hwm = std::stod(line.substr(6)) / 1048576.0;
    }
    return {rss, hwm};
}

uint64_t available_bytes() {
    std::ifstream f("/proc/meminfo");
    for (std::string line; std::getline(f, line);)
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

void write_bytes(const std::string& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), std::streamsize(bytes));
    if (!out)
        throw std::runtime_error("cannot write " + path);
}

// The rows of an encoded file into `out` (rows x row_bytes), read in parallel.
void read_encoded_rows(const std::string& path,
                       const std::string& kind,
                       size_t rows,
                       size_t row_bytes,
                       uint64_t seed,
                       void* out) {
    encoded_meta(path, kind, rows, row_bytes, seed);
    if (rows * row_bytes)
        io::bulk_read(path, kEncodedHeader, static_cast<uint8_t*>(out), rows * row_bytes);
}

size_t encoded_rows(const std::string& path,
                    const std::string& kind,
                    size_t row_bytes,
                    uint64_t seed) {
    return size_t(encoded_meta(path, kind, 0, row_bytes, seed).at("rows").u64());
}

void export_rows(const std::string& path,
                 const std::string& kind,
                 size_t rows,
                 size_t row_bytes,
                 const std::string& dtype,
                 uint64_t seed,
                 const void* data,
                 const std::string& extra = "") {
    write_encoded_header(path, kind, rows, row_bytes, dtype, seed, extra);
    std::ofstream out(path, std::ios::binary | std::ios::app);
    out.write(static_cast<const char*>(data), std::streamsize(rows * row_bytes));
    if (!out)
        throw std::runtime_error("cannot write " + path);
}

// Removes a spill directory once nothing else is in it.
void remove_empty_dir(const fs::path& dir) {
    std::error_code ec;
    if (fs::is_directory(dir, ec) && fs::is_empty(dir, ec))
        fs::remove(dir, ec);
}

// Frees a vector's storage. `v = {}` would keep the capacity, since it assigns an empty
// initializer list.
template <class T>
void release(std::vector<T>& v) {
    std::vector<T>().swap(v);
}

void zero_parallel(uint8_t* p, size_t bytes) {
    constexpr size_t block = size_t(1) << 20;
#pragma omp parallel for schedule(static)
    for (size_t b = 0; b < (bytes + block - 1) / block; ++b)
        std::memset(p + b * block, 0, std::min(block, bytes - b * block));
}

// Per-stage records for the manifest: seconds, memory after the stage, and the stage's report.
class stage_records {
public:
    void add(const std::string& name, double seconds, const std::string& report = "") {
        const auto [rss, hwm] = memory_gib();
        items_.push_back(fmt::format(
            "{stage}: {{\"seconds\": {seconds:g}, \"rss_gib\": {rss:g}, \"peak_gib\": {peak:g}"
            "{report}}}",
            "stage"_a = json::quote(name),
            "seconds"_a = seconds,
            "rss"_a = rss,
            "peak"_a = hwm,
            "report"_a = report.empty() ? std::string() : ", \"report\": " + report));
        print_stderr(
            "[mars_build --onepass] {stage}: {seconds:g} s, rss {rss:g} GiB, peak {peak:g} GiB",
            "stage"_a = name,
            "seconds"_a = seconds,
            "rss"_a = rss,
            "peak"_a = hwm);
    }

    std::string json() const {
        std::string out = "{";
        for (size_t i = 0; i < items_.size(); ++i)
            out += (i ? ",\n    " : "\n    ") + items_[i];
        return out + "\n  }";
    }

private:
    std::vector<std::string> items_;
};

// A tier file written in the background: the striped or plain write and the CRC32C of its image.
struct tier_write {
    std::string relative;
    storage::bundle_entry entry;
    std::shared_ptr<io::byte_buffer> image;
    uint64_t bytes = 0;
    std::future<double> written;
    std::future<uint32_t> crc;
    double seconds = 0;
    uint32_t crc_value = 0;

    // Waits for the write and the CRC and frees the image (once).
    void settle() {
        if (!written.valid())
            return;
        seconds = written.get();
        crc_value = crc.get();
        image.reset();
    }
};

// One residual width's records, spilled in token order during the raw pass (residual_source spill)
// and striped over the shard roots like a tier. Each raw chunk's records are written in the
// background while the next chunk is encoded, and the tier's layout reads them back by document.
struct residual_spill {
    std::string path;  // OUT/spill/residual<bits>.rec, or its sidecar with shard roots
    std::vector<std::string> shards;
    std::unique_ptr<io::striped_writer> writer;
    io::byte_buffer buffers[2];
    std::future<void> pending[2];
    std::unique_ptr<io::striped_handle> reader;
};

// The k-means training sample, spilled during the raw pass (sample_source spill) and striped like a
// tier. One file holds the rows in sample order, written a buffer at a time in the background. A
// second holds the same blocks with their rows grouped by parent by a stable counting sort, so
// each parent's rows form one run per block. Only the coarse k-means' subset stays in memory.
// train_hkm reads the sample through an hkm_sample (spilled_sample).
struct sample_spill {
    static constexpr size_t block_rows = size_t(1) << 20;  // per scan block and per sorted block
    // Rows written, rows the sampler takes, rows of the coarse subset.
    size_t dim = 0, total = 0, expected = 0, sub = 0;
    std::string path, sorted_path;
    std::vector<std::string> shards, sorted_shards;
    std::unique_ptr<io::striped_writer> writer;
    io::byte_buffer buffers[2];
    std::future<void> pending[2];
    size_t slot = 0, fill = 0;        // the buffer being filled and its rows
    uint64_t written = 0;             // bytes handed to the writer
    std::vector<float> subset;        // sub x dim
    std::vector<uint32_t> run_start;  // per sorted block: parents + 1 row offsets within the block
    size_t parents = 0;
    std::unique_ptr<io::striped_handle> sorted;

    size_t row_bytes() const { return dim * 4; }

    size_t buffer_rows() const { return buffers[0].size() / row_bytes(); }

    // The subset index of sample row j, or SIZE_MAX if the coarse subset (rows i * expected / sub)
    // does not hold it.
    size_t subset_index(size_t j) const {
        const size_t i = (j * sub + expected - 1) / expected;
        return i < sub && i * expected / sub == j ? i : SIZE_MAX;
    }

    // Writes the current buffer in the background, a partial one zero padded to whole pages.
    void flush() {
        const uint64_t bytes = fill * row_bytes(), padded = (bytes + 4095) / 4096 * 4096;
        uint8_t* data = buffers[slot].data();
        std::memset(data + bytes, 0, padded - bytes);
        io::striped_writer* w = writer.get();
        pending[slot] = std::async(std::launch::async,
                                   [w, data, padded, at = written] { w->write(at, data, padded); });
        written += bytes;
        slot ^= 1;
        fill = 0;
        if (pending[slot].valid())
            pending[slot].get();
    }
};
}  // namespace

onepass_config parse_onepass_config(const std::string& text, const std::string& base_dir) {
    onepass_config c;
    c.build = parse_build_config(text, base_dir, {"onepass"});
    const auto v = json::parse(text);
    // Defaults that differ from mars_build's: fp32 decisions at every level of the partition, and
    // only the placed bundle's residual tier.
    if (!(v.has("partition") && v.at("partition").has("coarse_rescore")))
        c.build.hkm.coarse_rescore = 8;
    if (!(v.has("residual") && v.at("residual").has("bits")))
        c.build.residual_bits = {8};
    auto resolve = [&](const std::string& p) {
        const fs::path path = p;
        return (path.is_relative() && !base_dir.empty() ? fs::path(base_dir) / path : path)
            .string();
    };
    if (!v.has("onepass"))
        return c;
    const auto& o = v.at("onepass");
    if (o.type != json::value::kind::object)
        throw std::invalid_argument("onepass must be a JSON object");
    static const char* keys[] = {"doc_order",
                                 "ivf_order",
                                 "flat_layout",
                                 "ivf_layout",
                                 "stripe_unit",
                                 "knn",
                                 "chain",
                                 "ivf_chain",
                                 "orders_out",
                                 "export_encoded",
                                 "export_partition",
                                 "assign_source",
                                 "write_threads",
                                 "residual_source",
                                 "residual_window",
                                 "sample_source",
                                 "chunk_rows",
                                 "residual_read_threads",
                                 "ivf_lookup"};
    for (const auto& [key, _] : o.fields)
        if (std::none_of(std::begin(keys), std::end(keys), [&](const char* k) { return key == k; }))
            throw std::invalid_argument("unknown configuration key onepass." + key);
    auto str = [&](const char* key, std::string& out, bool path) {
        if (o.has(key))
            out = path ? resolve(o.at(key).str()) : o.at(key).str();
    };
    str("doc_order", c.doc_order, true);
    str("ivf_order", c.ivf_order, true);
    str("flat_layout", c.flat_layout, false);
    str("ivf_layout", c.ivf_layout, false);
    str("ivf_chain", c.ivf_chain, false);
    str("orders_out", c.orders_out, true);
    str("export_encoded", c.export_encoded, true);
    str("export_partition", c.export_partition, true);
    str("assign_source", c.assign_source, false);
    str("residual_source", c.residual_source, false);
    str("sample_source", c.sample_source, false);
    if (o.has("stripe_unit"))
        c.stripe_unit = o.at("stripe_unit").u64();
    if (o.has("write_threads"))
        c.write_threads = size_t(o.at("write_threads").u64());
    if (o.has("residual_window"))
        c.residual_window = o.at("residual_window").u64();
    if (o.has("chunk_rows"))
        c.chunk_rows = size_t(o.at("chunk_rows").u64());
    if (o.has("residual_read_threads"))
        c.residual_read_threads = size_t(o.at("residual_read_threads").u64());
    if (o.has("ivf_lookup")) {
        if (o.at("ivf_lookup").type != json::value::kind::boolean)
            throw std::invalid_argument("onepass.ivf_lookup must be a boolean");
        c.ivf_lookup = o.at("ivf_lookup").flag;
    }
    if (o.has("knn")) {
        const auto& k = o.at("knn");
        for (const auto& [key, _] : k.fields)
            if (key != "k" && key != "iters" && key != "hops" && key != "rev" && key != "stop" &&
                key != "kernel" && key != "factors" && key != "incremental" && key != "start" &&
                key != "seed" && key != "graph" && key != "mean_dot")
                throw std::invalid_argument("unknown configuration key onepass.knn." + key);
        if (k.has("k"))
            c.knn.k = size_t(k.at("k").u64());
        if (k.has("iters"))
            c.knn.iters = size_t(k.at("iters").u64());
        if (k.has("hops"))
            c.knn.hops = size_t(k.at("hops").u64());
        if (k.has("rev"))
            c.knn.rev = size_t(k.at("rev").u64());
        if (k.has("stop"))
            c.knn.stop = k.at("stop").number;
        if (k.has("kernel"))
            c.knn.kernel = k.at("kernel").str();
        if (k.has("factors"))
            c.knn.constant_factor = k.at("factors").str() == "none";
        if (k.has("incremental"))
            c.knn.incremental = k.at("incremental").flag;
        if (k.has("start"))
            c.knn.nndescent_start = k.at("start").str() != "exact";
        if (k.has("seed"))
            c.knn.seed = k.at("seed").u64();
        if (k.has("mean_dot")) {  // int16 (default) or fp32: knn_graph_options::mean_int16
            const std::string m = k.at("mean_dot").str();
            if (m != "fp32" && m != "int16")
                throw std::invalid_argument("onepass.knn.mean_dot must be fp32 or int16");
            c.knn.mean_int16 = m == "int16";
        }
        // The 1-bit Chamfer graph is the only graph.
        if (k.has("graph") && k.at("graph").str() != "chamfer")
            throw std::invalid_argument(
                "onepass.knn.graph must be chamfer (the 1-bit Chamfer graph)");
    }
    if (o.has("chain")) {
        const auto& ch = o.at("chain");
        for (const auto& [key, _] : ch.fields)
            if (key != "variant" && key != "k" && key != "seed")
                throw std::invalid_argument("unknown configuration key onepass.chain." + key);
        if (ch.has("variant"))
            c.chain_variant = ch.at("variant").str();
        if (ch.has("k"))
            c.chain_k = size_t(ch.at("k").u64());
        if (ch.has("seed"))
            c.chain_seed = ch.at("seed").u64();
    }
    if (c.assign_source != "auto" && c.assign_source != "memory" && c.assign_source != "reread")
        throw std::invalid_argument("onepass.assign_source must be auto, memory or reread");
    if (c.residual_source != "spill" && c.residual_source != "memory")
        throw std::invalid_argument("onepass.residual_source must be spill or memory");
    if (!c.chunk_rows || c.chunk_rows % 4096)
        throw std::invalid_argument("onepass.chunk_rows: a multiple of 4096");
    if (c.sample_source != "spill" && c.sample_source != "memory")
        throw std::invalid_argument("onepass.sample_source must be spill or memory");
    if (c.ivf_chain != "chain" && c.ivf_chain != "both")
        throw std::invalid_argument("onepass.ivf_chain: chain or both");
    if (!c.stripe_unit || c.stripe_unit % 4096)
        throw std::invalid_argument("onepass.stripe_unit: a multiple of 4096");
    search::flat_layout_options(c.flat_layout);
    parse_ivf_placement(c.ivf_layout);
    if (c.chain_k > c.knn.k && c.doc_order.empty())
        throw std::invalid_argument("onepass.chain.k exceeds knn.k");
    return c;
}

std::string to_json(const onepass_config& c) {
    auto flag = [](bool b) {
        return b ? "true" : "false";
    };
    return fmt::format(
        "{{\"build\": {build},\n"
        " \"residual_bits\": [{residual_bits}], \"doc_order\": {doc_order}, "
        "\"ivf_order\": {ivf_order}, \"flat_layout\": {flat_layout}, "
        "\"ivf_layout\": {ivf_layout}, \"stripe_unit\": {stripe_unit},\n"
        " \"knn\": {{\"k\": {k}, \"iters\": {iters}, \"hops\": {hops}, \"rev\": {rev}, "
        "\"stop\": {stop:g}, \"kernel\": {kernel}, \"factors\": {factors}, "
        "\"incremental\": {incremental}, \"start\": {start}, \"seed\": {knn_seed}, "
        "\"graph\": \"chamfer\", \"mean_dot\": {mean_dot}}}, "
        "\"chain\": {{\"variant\": {chain_variant}, \"k\": {chain_k}, \"seed\": {chain_seed}}}, "
        "\"ivf_chain\": {ivf_chain},\n"
        " \"orders_out\": {orders_out}, \"export_encoded\": {export_encoded}, \"export_partition\": {export_partition}, "
        "\"assign_source\": {assign_source}, \"write_threads\": {write_threads}, "
        "\"residual_source\": {residual_source}, \"residual_window\": {residual_window}, "
        "\"sample_source\": {sample_source}, \"chunk_rows\": {chunk_rows}, "
        "\"residual_read_threads\": {residual_read_threads}, \"ivf_lookup\": {ivf_lookup}}}",
        "build"_a = to_json(c.build),
        "residual_bits"_a = fmt::join(c.build.residual_bits, ", "),
        "doc_order"_a = json::quote(c.doc_order),
        "ivf_order"_a = json::quote(c.ivf_order),
        "flat_layout"_a = json::quote(c.flat_layout),
        "ivf_layout"_a = json::quote(c.ivf_layout),
        "stripe_unit"_a = c.stripe_unit,
        "k"_a = c.knn.k,
        "iters"_a = c.knn.iters,
        "hops"_a = c.knn.hops,
        "rev"_a = c.knn.rev,
        "stop"_a = c.knn.stop,
        "kernel"_a = json::quote(c.knn.kernel),
        "factors"_a = json::quote(c.knn.constant_factor ? "none" : "fp32"),
        "incremental"_a = flag(c.knn.incremental),
        "start"_a = json::quote(c.knn.nndescent_start ? "nndescent" : "exact"),
        "knn_seed"_a = c.knn.seed,
        "mean_dot"_a = json::quote(c.knn.mean_int16 ? "int16" : "fp32"),
        "chain_variant"_a = json::quote(c.chain_variant),
        "chain_k"_a = c.chain_k,
        "chain_seed"_a = c.chain_seed,
        "ivf_chain"_a = json::quote(c.ivf_chain),
        "orders_out"_a = json::quote(c.orders_out),
        "export_encoded"_a = json::quote(c.export_encoded),
        "export_partition"_a = json::quote(c.export_partition),
        "assign_source"_a = json::quote(c.assign_source),
        "write_threads"_a = c.write_threads,
        "residual_source"_a = json::quote(c.residual_source),
        "residual_window"_a = c.residual_window,
        "sample_source"_a = json::quote(c.sample_source),
        "chunk_rows"_a = c.chunk_rows,
        "residual_read_threads"_a = c.residual_read_threads,
        "ivf_lookup"_a = flag(c.ivf_lookup));
}

// The spilled sample as train_hkm reads it. scan reads the sample file in blocks with the next read
// in flight. parents_known reads each block again, sorts its rows by parent (a stable counting
// sort) and writes them to the sorted file at the same offset, one block in flight each way.
// parent_rows reads the parent's run from every sorted block.
hkm_sample spilled_sample(sample_spill& sp, size_t write_threads, uint64_t stripe_unit) {
    hkm_sample s;
    s.n = sp.total;
    const size_t dim = sp.dim, rb = sp.row_bytes(), B = sample_spill::block_rows;
    const size_t blocks = (sp.total + B - 1) / B;
    auto block_rows = [&sp, B](size_t k) {
        return std::min(B, sp.total - k * B);
    };
    auto block_bytes = [&sp, B, rb](size_t k) {  // the file is whole pages
        return (std::min(B, sp.total - k * B) * rb + 4095) / 4096 * 4096;
    };
    // Reads every block of `path` in order with the next in flight: f(k, rows).
    auto blocks_of = [=](const std::string& path, const std::function<void(size_t, uint8_t*)>& f) {
        io::byte_buffer buf[2] = {io::byte_buffer(B * rb), io::byte_buffer(B * rb)};
        auto read = [&](size_t k) {
            io::bulk_read(path, k * B * rb, buf[k % 2].data(), block_bytes(k), 16);
        };
        auto next = std::async(std::launch::async, read, size_t(0));
        for (size_t k = 0; k < blocks; ++k) {
            next.get();
            if (k + 1 < blocks)
                next = std::async(std::launch::async, read, k + 1);
            f(k, buf[k % 2].data());
        }
    };
    s.coarse_subset = [&sp, dim](size_t sub, float* dst) {
        if (sub != sp.sub)
            throw std::logic_error("sample spill: subset size");
        std::memcpy(dst, sp.subset.data(), sub * dim * 4);
        std::vector<float>().swap(sp.subset);
    };
    s.scan = [=, &sp](const hkm_sample::block_fn& f) {
        blocks_of(sp.path, [&](size_t k, uint8_t* rows) {
            f(k * B, block_rows(k), reinterpret_cast<const float*>(rows));
        });
    };
    s.parents_known = [=, &sp](const std::vector<uint32_t>& labels,
                               const std::vector<size_t>& start) {
        const size_t P = start.size() - 1;
        sp.parents = P;
        sp.run_start.assign(blocks * (P + 1), 0);
        io::striped_writer writer(sp.sorted_path, sp.sorted_shards, stripe_unit, write_threads);
        io::byte_buffer out[2] = {io::byte_buffer(B * rb), io::byte_buffer(B * rb)};
        std::future<void> pending;
        blocks_of(sp.path, [&](size_t k, uint8_t* rows) {
            const size_t count = block_rows(k);
            uint32_t* run = sp.run_start.data() + k * (P + 1);
            for (size_t i = 0; i < count; ++i)
                ++run[labels[k * B + i] + 1];
            for (size_t p = 0; p < P; ++p)
                run[p + 1] += run[p];
            std::vector<uint32_t> cursor(run, run + P);
            uint8_t* to = out[k % 2].data();
            if (pending.valid())
                pending.get();  // block k - 1's write, which uses the other buffer
            for (size_t i = 0; i < count; ++i)
                std::memcpy(to + size_t(cursor[labels[k * B + i]]++) * rb, rows + i * rb, rb);
            const uint64_t bytes = block_bytes(k);
            std::memset(to + count * rb, 0, bytes - count * rb);
            pending = std::async(std::launch::async, [&writer, to, bytes, at = k * B * rb] {
                writer.write(at, to, bytes);
            });
        });
        if (pending.valid())
            pending.get();
        writer.finish();
        sp.sorted = std::make_unique<io::striped_handle>(sp.sorted_path, O_RDONLY | O_DIRECT);
    };
    s.parent_rows = [=, &sp](size_t p, const uint32_t*, size_t count, float* dst) {
        const io::striped_file& view = sp.sorted->view();
        thread_local io::byte_buffer bounce;
        size_t done = 0;
        for (size_t k = 0; k < blocks; ++k) {
            const uint32_t* run = sp.run_start.data() + k * (sp.parents + 1);
            const size_t len = run[p + 1] - run[p];
            if (!len)
                continue;
            const uint64_t b0 = (k * B + run[p]) * rb, b1 = b0 + len * rb;
            const uint64_t a0 = b0 / 4096 * 4096, a1 = (b1 + 4095) / 4096 * 4096;
            if (bounce.size() < a1 - a0)
                bounce = io::byte_buffer(std::max<uint64_t>(a1 - a0, uint64_t(1) << 20));
            io::pread_striped(view, bounce.data(), a1 - a0, a0);
            std::memcpy(
                reinterpret_cast<uint8_t*>(dst) + done * rb, bounce.data() + (b0 - a0), len * rb);
            done += len;
        }
        if (done != count)
            throw std::logic_error("sample spill: parent rows");
    };
    return s;
}

void build_onepass(const onepass_config& c,
                   const std::string& out_dir,
                   const std::vector<std::string>& shard_roots,
                   const std::string& command) {
    const auto started = clock_type::now();
    const build_config& b = c.build;
    if (b.threads)
        omp_set_num_threads(int(b.threads));
    if (!shard_roots.empty() && (shard_roots.size() < 2 || shard_roots.size() > 255))
        throw std::invalid_argument("--onepass: give no shard roots or 2..255");
    for (size_t bits : b.residual_bits)
        if (bits != 4 && bits != 8)
            throw std::invalid_argument("residual.bits entries must be 4 or 8");
    const fs::path out = out_dir;
    if (fs::exists(out / "manifest.json"))
        throw std::invalid_argument("refusing to overwrite " + out_dir);
    stage_records stages;
    auto t = clock_type::now();

    const auto doclens = load_doclens(b.doclens);
    const size_t docs = doclens.size();
    std::vector<size_t> doc_first(docs + 1, 0);
    for (size_t i = 0; i < docs; ++i)
        doc_first[i + 1] = doc_first[i] + size_t(doclens[i]);
    const raw_file raw(b.data);
    const size_t n = raw.n(), d = raw.d(), dim = (d + 63) / 64 * 64, code_bytes = dim / 8;
    if (doc_first[docs] != n)
        throw std::invalid_argument("document lengths do not sum to the embedding count");
    // Document offsets and build-time token ids are 64-bit (core/token_types.hpp); the IVF lookup
    // tier's 32-bit positions bound the corpus at about 2^32 tokens (write_ivf_lookup_from_lists),
    // so a larger corpus is built with onepass.ivf_lookup false.
    std::unique_ptr<rabitq::Rotator<float>> rot(rabitq::choose_rotator_with_seed<float>(
        d, rabitq::RotatorType::FhtKacRotator, dim, b.rotation_seed));
    const auto flat_options = [&] {
        std::string canonical;
        auto o = search::flat_layout_options(c.flat_layout, &canonical);
        return std::pair{o, canonical + "-ordered"};
    }();
    const auto ivf_place = parse_ivf_placement(c.ivf_layout);
    print_stderr(
        "[mars_build --onepass] {tokens} tokens, {documents} documents, dim {dim} (padded {padded}), "
        "{threads} threads, {roots} shard roots",
        "tokens"_a = n,
        "documents"_a = docs,
        "dim"_a = d,
        "padded"_a = dim,
        "threads"_a = omp_get_max_threads(),
        "roots"_a = shard_roots.size());

    // What this build computes and what it is given.
    const bool encoded = !b.encoded_from.empty();
    const bool encoded_codes = encoded && fs::exists(fs::path(b.encoded_from) / "codes.u8");
    const bool own_partition = !encoded;
    const bool need_means = c.doc_order.empty();
    if (need_means && d != 128)
        throw std::invalid_argument("--onepass: the kNN graph needs 128 dimensions");
    const bool raw_pass = !encoded_codes || need_means;
    const uint64_t seed = b.rotation_seed;

    // ---- The arrays the tiers come from ----
    aligned_vector_64<char> codes(n * code_bytes);
    std::vector<float> factors(n);
    std::vector<uint32_t> labels, leaf_parent;
    std::vector<float> reps, coarse;
    std::map<size_t, io::byte_buffer> residual;  // bits -> token-order records (in memory)
    std::map<size_t, residual_spill> spills;     // bits -> token-order records (on the drives)
    const bool spill_residual =
        !encoded_codes && c.residual_source == "spill" && c.export_encoded.empty();
    const size_t chunk_rows = c.chunk_rows;
    const size_t write_threads =
        c.write_threads ? c.write_threads : std::max<size_t>(8, 4 * shard_roots.size());
    auto record_bytes = [&](size_t bits) {
        return dim * bits / 8 + 4;
    };
    std::vector<float> means(need_means ? docs * 128 : 0, 0.f);
    std::string partition_report = "null";

    // ---- Import (encoded_from) ----
    if (encoded) {
        t = clock_type::now();
        const fs::path from = b.encoded_from;
        labels.resize(n);
        read_encoded_rows((from / "labels.u32").string(), "labels", n, 4, seed, labels.data());
        const size_t leaves =
            encoded_rows((from / "leaf_parent.u32").string(), "leaf_parent", 4, seed);
        leaf_parent.resize(leaves);
        read_encoded_rows((from / "leaf_parent.u32").string(),
                          "leaf_parent",
                          leaves,
                          4,
                          seed,
                          leaf_parent.data());
        for (uint32_t l : labels)
            if (l >= leaves)
                throw std::invalid_argument("encoded_from: label out of range");
        reps.resize(leaves * dim);
        read_encoded_rows((from / "representatives.f32").string(),
                          "representatives",
                          leaves,
                          dim * 4,
                          seed,
                          reps.data());
        const size_t parents =
            encoded_rows((from / "coarse.f32").string(), "coarse", dim * 4, seed);
        coarse.resize(parents * dim);
        read_encoded_rows(
            (from / "coarse.f32").string(), "coarse", parents, dim * 4, seed, coarse.data());
        if (encoded_codes) {
            read_encoded_rows(
                (from / "codes.u8").string(), "codes", n, code_bytes, seed, codes.data());
            read_encoded_rows(
                (from / "factors.f32").string(), "factors", n, 4, seed, factors.data());
            for (size_t bits : b.residual_bits) {
                const std::string rec =
                    (from / ("residual" + std::to_string(bits) + ".rec")).string();
                const auto meta = encoded_meta(rec, "residual", n, record_bytes(bits), seed);
                if (meta.at("bits").u64() != bits)
                    throw std::invalid_argument(rec + ": residual width");
                residual[bits] = io::byte_buffer(n * record_bytes(bits));
                io::bulk_read(rec, kEncodedHeader, residual[bits].data(), n * record_bytes(bits));
            }
        }
        stages.add("import",
                   since(t),
                   "{\"encoded_from\": " + json::quote(fs::absolute(from).string()) +
                       ", \"codes\": " + (encoded_codes ? "true" : "false") + "}");
    }

    // ---- Raw pass ----
    // When the partition is trained here: the training sample and held-out rows, or the sample
    // on the drives (sample_source spill), and every rotated row for an assignment from memory.
    row_sample rows;
    std::unique_ptr<sample_spill> sspill;
    io::byte_buffer rotated_store;
    bool assign_from_memory = false;
    if (own_partition) {
        const uint64_t need = uint64_t(n) * dim * 4;
        assign_from_memory =
            c.assign_source == "memory" ||
            (c.assign_source == "auto" && double(need) < 0.45 * double(available_bytes()));
        if (assign_from_memory)
            rotated_store = io::byte_buffer(need);
    }
    if (raw_pass) {
        t = clock_type::now();
        const bool encode = !encoded_codes, rotate = encode || own_partition;
        if (encode)
            for (size_t bits : b.residual_bits) {
                if (!spill_residual) {
                    residual[bits] = io::byte_buffer(n * record_bytes(bits));
                    continue;
                }
                auto& sp = spills[bits];
                const std::string relative = "spill/residual" + std::to_string(bits) + ".rec";
                sp.path = (out / relative).string();
                for (const auto& root : shard_roots)
                    sp.shards.push_back(io::shard_path(root, out_dir, relative));
                sp.writer = std::make_unique<io::striped_writer>(
                    sp.path, sp.shards, c.stripe_unit, write_threads);
                const size_t chunk_bytes = chunk_rows * record_bytes(bits);
                if (chunk_bytes % sp.writer->piece())
                    throw std::invalid_argument(
                        "--onepass: residual spill chunks must be whole stripe units");
                for (auto& buf : sp.buffers)
                    buf = io::byte_buffer(chunk_bytes);
            }
        const auto search =
            b.residual_search == "exact" ? scale_search::sorted : scale_search::grid;
        const auto sampler = make_row_sampler(n, b.sample, b.holdout, b.hkm.seed);
        if (own_partition && c.sample_source == "spill") {
            sspill = std::make_unique<sample_spill>();
            auto& sp = *sspill;
            sp.dim = dim;
            size_t expected = 0;
#pragma omp parallel for reduction(+ : expected)
            for (size_t r = 0; r < n; ++r)
                expected += sampler.take(r) ? 1 : 0;
            sp.expected = expected;
            sp.sub = std::min(expected, b.hkm.parents * b.hkm.coarse_points);
            sp.subset.resize(sp.sub * dim);
            sp.path = (out / "spill/sample.f32").string();
            sp.sorted_path = (out / "spill/sample-by-parent.f32").string();
            for (const auto& root : shard_roots) {
                sp.shards.push_back(io::shard_path(root, out_dir, "spill/sample.f32"));
                sp.sorted_shards.push_back(
                    io::shard_path(root, out_dir, "spill/sample-by-parent.f32"));
            }
            sp.writer = std::make_unique<io::striped_writer>(
                sp.path, sp.shards, c.stripe_unit, write_threads);
            const size_t block_bytes = sample_spill::block_rows * sp.row_bytes();
            if ((block_bytes / 2) % sp.writer->piece())
                throw std::invalid_argument(
                    "--onepass: sample spill buffers must be whole stripe units");
            for (auto& buf : sp.buffers)
                buf = io::byte_buffer(block_bytes / 2);
        } else if (own_partition) {
            rows.sample.reserve(size_t(double(n) * sampler.rate * 1.01 + 1024) * dim);
            rows.held.reserve(size_t(double(n) * sampler.hold_rate * 1.1 + 1024) * dim);
        }
        std::vector<float> chunk_rotated;
        double rotate_s = 0, encode_s = 0, sample_s = 0, means_s = 0;
        std::exception_ptr failure;
        stream(raw, chunk_rows, [&](size_t first, size_t count, const float* raw_rows) {
            auto lap = clock_type::now();
            float* rot_rows = nullptr;
            if (rotate) {
                if (assign_from_memory) {
                    rot_rows = reinterpret_cast<float*>(rotated_store.data()) + first * dim;
                } else {
                    chunk_rotated.resize(count * dim);
                    rot_rows = chunk_rotated.data();
                }
#pragma omp parallel for schedule(static)
                for (size_t i = 0; i < count; ++i)
                    rot->rotate(raw_rows + i * d, rot_rows + i * dim);
            }
            rotate_s += since(lap);
            lap = clock_type::now();
            if (encode) {
                auto* words = reinterpret_cast<uint64_t*>(codes.data());
                // Where each width's records go: token t at base + (t - from) * record bytes.
                struct target {
                    size_t bits;
                    uint8_t* base;
                    size_t from;
                };
                std::vector<target> targets;
                const size_t slot = (first / chunk_rows) % 2;
                for (auto& [bits, records] : residual)
                    targets.push_back({bits, records.data(), 0});
                for (auto& [bits, sp] : spills) {
                    if (sp.pending[slot].valid())
                        sp.pending[slot].get();
                    targets.push_back({bits, sp.buffers[slot].data(), first});
                }
#pragma omp parallel for schedule(static)
                for (size_t i = 0; i < count; ++i) {
                    try {
                        const size_t token = first + i;
                        const float* row = rot_rows + i * dim;
                        uint64_t* code = words + token * (dim / 64);
                        encode_one_bit(row, dim, code, &factors[token]);
                        for (const auto& tg : targets)
                            search::encode_residual_record(
                                row,
                                dim,
                                reinterpret_cast<const uint8_t*>(code),
                                tg.bits,
                                search,
                                tg.base + (token - tg.from) * record_bytes(tg.bits));
                    } catch (...) {
#pragma omp critical(onepass_encode)
                        if (!failure)
                            failure = std::current_exception();
                    }
                }
                if (failure)
                    std::rethrow_exception(failure);
                // The file is whole pages, so the last chunk's tail is zeros.
                for (auto& [bits, sp] : spills) {
                    const uint64_t bytes = count * record_bytes(bits),
                                   padded = (bytes + 4095) / 4096 * 4096;
                    uint8_t* data = sp.buffers[slot].data();
                    std::memset(data + bytes, 0, padded - bytes);
                    io::striped_writer* writer = sp.writer.get();
                    sp.pending[slot] =
                        std::async(std::launch::async,
                                   [writer, data, padded, at = first * record_bytes(bits)] {
                                       writer->write(at, data, padded);
                                   });
                }
            }
            encode_s += since(lap);
            lap = clock_type::now();
            if (own_partition) {  // the rows sample_rows would choose, in row order
                std::vector<uint32_t> picked, kept;
                for (size_t i = 0; i < count; ++i) {
                    if (sampler.take(first + i))
                        picked.push_back(uint32_t(i));
                    else if (sampler.hold(first + i))
                        kept.push_back(uint32_t(i));
                }
                // Into the spill buffers, a buffer at a time.
                for (size_t j = 0; sspill && j < picked.size();) {
                    auto& sp = *sspill;
                    const size_t take = std::min(sp.buffer_rows() - sp.fill, picked.size() - j);
                    float* dst =
                        reinterpret_cast<float*>(sp.buffers[sp.slot].data()) + sp.fill * dim;
#pragma omp parallel for schedule(static)
                    for (size_t q = 0; q < take; ++q) {
                        const float* src = rot_rows + size_t(picked[j + q]) * dim;
                        std::memcpy(dst + q * dim, src, dim * 4);
                        const size_t i = sp.subset_index(sp.total + q);
                        if (i != SIZE_MAX)
                            std::memcpy(sp.subset.data() + i * dim, src, dim * 4);
                    }
                    sp.fill += take;
                    sp.total += take;
                    j += take;
                    if (sp.fill == sp.buffer_rows())
                        sp.flush();
                }
                for (auto [list, dst] :
                     {std::pair{&picked, &rows.sample}, std::pair{&kept, &rows.held}}) {
                    if (sspill && dst == &rows.sample)
                        continue;
                    const size_t base = dst->size();
                    dst->resize(base + list->size() * dim);
#pragma omp parallel for schedule(static)
                    for (size_t j = 0; j < list->size(); ++j)
                        std::memcpy(dst->data() + base + j * dim,
                                    rot_rows + size_t((*list)[j]) * dim,
                                    dim * 4);
                }
            }
            sample_s += since(lap);
            lap = clock_type::now();
            if (need_means) {  // the documents overlapping the chunk, tokens added in order
                const size_t last = first + count;
                const size_t d0 =
                    size_t(std::upper_bound(doc_first.begin(), doc_first.end(), first) -
                           doc_first.begin()) -
                    1;
                const size_t d1 =
                    size_t(std::lower_bound(doc_first.begin(), doc_first.end(), last) -
                           doc_first.begin());  // the first document starting at or after `last`
#pragma omp parallel for schedule(dynamic, 256)
                for (size_t doc = d0; doc < std::min(d1, docs); ++doc) {
                    const size_t t0 = std::max(doc_first[doc], first),
                                 t1 = std::min(doc_first[doc + 1], last);
                    float* m = means.data() + doc * 128;
                    for (size_t tok = t0; tok < t1; ++tok)
                        add_unit_token(raw_rows + (tok - first) * d, m);
                    if (doc_first[doc + 1] <= last)
                        finish_unit_mean(m);
                }
            }
            means_s += since(lap);
        });
        for (auto& [bits, sp] : spills) {
            for (auto& f : sp.pending)
                if (f.valid())
                    f.get();
            sp.writer->finish();
            sp.writer.reset();
            for (auto& buf : sp.buffers)
                buf = io::byte_buffer();
            sp.reader = std::make_unique<io::striped_handle>(sp.path, O_RDONLY | O_DIRECT);
        }
        if (sspill) {
            auto& sp = *sspill;
            if (sp.total != sp.expected)
                throw std::logic_error("sample spill: row count");
            if (sp.fill)
                sp.flush();
            for (auto& f : sp.pending)
                if (f.valid())
                    f.get();
            sp.writer->finish();
            sp.writer.reset();
            for (auto& buf : sp.buffers)
                buf = io::byte_buffer();
        }
        rows.sampled = sspill ? sspill->total : rows.sample.size() / dim;
        rows.held_rows = rows.held.size() / dim;
        const double pass_s = since(t);
        stages.add(
            "raw_pass",
            pass_s,
            fmt::format("{{\"raw_bytes\": {raw_bytes}, \"read_gb_per_s\": {read_gb_per_s:g}, "
                        "\"rotate\": {rotate:g}, \"encode\": {encode:g}, \"sample\": {sample:g}, "
                        "\"means\": {means:g}, \"read_wait\": {read_wait:g}, "
                        "\"sampled\": {sampled}, \"held\": {held}, "
                        "\"rotated_in_memory\": {rotated_in_memory}, "
                        "\"residual_spilled\": {residual_spilled}, "
                        "\"sample_spilled\": {sample_spilled}}}",
                        "raw_bytes"_a = 8 + n * d * 4,
                        "read_gb_per_s"_a = double(n * d * 4) / pass_s / 1e9,
                        "rotate"_a = rotate_s,
                        "encode"_a = encode_s,
                        "sample"_a = sample_s,
                        "means"_a = means_s,
                        "read_wait"_a = pass_s - rotate_s - encode_s - sample_s - means_s,
                        "sampled"_a = rows.sampled,
                        "held"_a = rows.held_rows,
                        "rotated_in_memory"_a = assign_from_memory ? "true" : "false",
                        "residual_spilled"_a = spills.empty() ? "false" : "true",
                        "sample_spilled"_a = sspill ? "true" : "false"));
    }

    // ---- Partition: train, held-out report, assign ----
    if (own_partition) {
        t = clock_type::now();
        hkm_timing timing;
        const auto model =
            sspill ? train_hkm(
                         spilled_sample(*sspill, write_threads, c.stripe_unit), dim, b.hkm, &timing)
                   : train_hkm(rows.sample.data(), rows.sampled, dim, b.hkm, &timing);
        if (sspill) {
            for (const auto& f : sspill->shards)
                fs::remove(f);
            for (const auto& f : sspill->sorted_shards)
                fs::remove(f);
            for (const auto& f : {sspill->path, sspill->sorted_path}) {
                fs::remove(f);
                fs::remove(f + ".stripes");
            }
            remove_empty_dir(out / "spill");
            for (const auto& f : sspill->shards)
                remove_empty_dir(fs::path(f).parent_path());
            sspill.reset();
        }
        const double train_s = since(t);
        release(rows.sample);
        stages.add("hkm_train", train_s);
        auto lap = clock_type::now();
        const std::string holdout = holdout_report(model, rows, dim, b.hkm.kind, true);
        release(rows.held);
        stages.add("holdout", since(lap));
        lap = clock_type::now();
        labels.resize(n);
        double token_mse = 0;
        std::string breakdown;
        if (assign_from_memory) {
            assign_profile phases;
            const size_t chunk = chunk_rows;
            std::unique_ptr<uint16_t[]> bf16(
                kernels::nearest::uses_bf16(b.hkm.kind) ? new uint16_t[chunk * dim] : nullptr);
            std::vector<float> score;
            const float* all = reinterpret_cast<const float*>(rotated_store.data());
            for (size_t first = 0; first < n; first += chunk) {
                const size_t count = std::min(chunk, n - first);
                const row_block block(all + first * dim, count, dim, b.hkm.kind, bf16.get());
                score.resize(count);
                assign(model, block, b.hkm.probes, labels.data() + first, score.data(), &phases);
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
                R"({{"coarse":{coarse:g},"bucket":{bucket:g},"leaf":{leaf:g},"select":{select:g}}})",
                "coarse"_a = phases.coarse_s,
                "bucket"_a = phases.bucket_s,
                "leaf"_a = phases.leaf_s,
                "select"_a = phases.select_s);
        } else {
            auto assigned = assign_tokens(raw, *rot, dim, model, b.hkm, {}, chunk_rows);
            labels = std::move(assigned.label);
            token_mse = assigned.token_mse;
            breakdown = assigned.breakdown;
        }
        rotated_store = io::byte_buffer();
        const double assign_s = since(lap);
        stages.add("hkm_assign", assign_s);
        reps = model.leaves;
        coarse = model.coarse;
        leaf_parent = model.leaf_parent;
        partition_report = fmt::format(
            "{{\"sample\": {sample}, \"parents\": {parents}, \"leaves\": {leaves}, "
            "\"backend\": {backend}, \"coarse_rescore\": {coarse_rescore}, "
            "\"seconds\": {{\"coarse\": {coarse_s:g}, \"split\": {split_s:g}, "
            "\"leaves\": {leaf_s:g}, \"train\": {train_s:g}, \"assign\": {assign_s:g}}}, "
            "\"sample_mse\": {{\"coarse\": {coarse_mse:g}, \"leaf\": {leaf_mse:g}}}, "
            "\"token_mse\": {token_mse:g}, \"holdout\": {holdout}, "
            "\"assign_breakdown\": {breakdown}}}",
            "sample"_a = rows.sampled,
            "parents"_a = model.parents(),
            "leaves"_a = model.leaf_count(),
            "backend"_a = json::quote(kernels::nearest::name(b.hkm.kind)),
            "coarse_rescore"_a = b.hkm.coarse_rescore,
            "coarse_s"_a = timing.coarse_s,
            "split_s"_a = timing.split_s,
            "leaf_s"_a = timing.leaf_s,
            "train_s"_a = train_s,
            "assign_s"_a = assign_s,
            "coarse_mse"_a = model.coarse_objective,
            "leaf_mse"_a = model.leaf_objective,
            "token_mse"_a = token_mse,
            "holdout"_a = holdout,
            "breakdown"_a = breakdown);
    }
    const size_t leaves = leaf_parent.size(), parents = coarse.size() / dim;

    // ---- Encoded export, for checks ----
    // The partition alone (export_partition): what encoded_from needs to re-encode another layout.
    if (!c.export_partition.empty()) {
        t = clock_type::now();
        const fs::path e = c.export_partition;
        fs::create_directories(e);
        export_rows((e / "labels.u32").string(), "labels", n, 4, "uint32", seed, labels.data());
        export_rows((e / "leaf_parent.u32").string(),
                    "leaf_parent",
                    leaves,
                    4,
                    "uint32",
                    seed,
                    leaf_parent.data());
        export_rows((e / "representatives.f32").string(),
                    "representatives",
                    leaves,
                    dim * 4,
                    "float32",
                    seed,
                    reps.data());
        export_rows((e / "coarse.f32").string(),
                    "coarse",
                    parents,
                    dim * 4,
                    "float32",
                    seed,
                    coarse.data());
        stages.add("export_partition", since(t));
    }
    if (!c.export_encoded.empty()) {
        t = clock_type::now();
        const fs::path e = c.export_encoded;
        fs::create_directories(e);
        export_rows((e / "labels.u32").string(), "labels", n, 4, "uint32", seed, labels.data());
        export_rows((e / "leaf_parent.u32").string(),
                    "leaf_parent",
                    leaves,
                    4,
                    "uint32",
                    seed,
                    leaf_parent.data());
        export_rows((e / "representatives.f32").string(),
                    "representatives",
                    leaves,
                    dim * 4,
                    "float32",
                    seed,
                    reps.data());
        export_rows((e / "coarse.f32").string(),
                    "coarse",
                    parents,
                    dim * 4,
                    "float32",
                    seed,
                    coarse.data());
        export_rows((e / "codes.u8").string(), "codes", n, code_bytes, "uint8", seed, codes.data());
        export_rows((e / "factors.f32").string(), "factors", n, 4, "float32", seed, factors.data());
        for (auto& [bits, records] : residual)
            export_rows((e / ("residual" + std::to_string(bits) + ".rec")).string(),
                        "residual",
                        n,
                        record_bytes(bits),
                        "uint8",
                        seed,
                        records.data(),
                        ", \"bits\": " + std::to_string(bits) + ", \"layout\": \"codes,scale\"");
        stages.add("export_encoded", since(t));
    }

    // ---- The 1-bit index ----
    t = clock_type::now();
    for (size_t bits : b.residual_bits)
        if (!residual.count(bits) && !spills.count(bits))
            throw std::logic_error("residual records missing");
    // Stays valid when `codes` is moved into the index.
    const uint8_t* code_ptr = reinterpret_cast<const uint8_t*>(codes.data());
    const float* factor_ptr = factors.data();
    auto lists = build_inverted_lists(labels, leaves);
    release(labels);
    const std::string sizes = partition_sizes_json(lists.pos);
    mvr_index index(
        d,
        rabitq::choose_rotator_with_seed<float>(d, rabitq::RotatorType::FhtKacRotator, dim, seed),
        std::move(codes),
        std::move(factors),
        std::move(lists.inv),
        std::move(lists.pos),
        doclens);
    const auto identity = search::index_identity(index);
    const uint64_t ivf_identity = storage::ivf_fingerprint(index);
    stages.add("index", since(t), "{\"partition_sizes\": " + sizes + "}");

    storage::bundle_writer bundle(out_dir);
    bundle.record_hashes(b.hash);
    fs::create_directories(out / "router");
    fs::create_directories(out / "base/ivf");
    // ---- Small files: rotation, documents, routers, IVF lookup ----
    t = clock_type::now();
    {
        const std::string path = (out / "rotation.bin").string();
        std::ofstream f(path, std::ios::binary);
        doc_format::write_header(
            f, {n, d, leaves, 4, dim, rabitq::RotatorType::FhtKacRotator}, path);
        doc_format::save_rotator(f, *rot, path);
        if (!f)
            throw std::runtime_error("cannot write " + path);
    }
    fs::copy_file(b.doclens, out / "documents.bin");
    for (size_t bits : b.router_bits)
        search::build_rabitq_ivf(
            (out / ("router/rabitq-1+" + std::to_string(bits) + "bit.bin")).string(),
            reps.data(),
            leaves,
            dim,
            coarse.data(),
            parents,
            leaf_parent.data(),
            bits);
    if (!b.router_leaves.empty())
        search::build_ivf_router((out / search::kIvfRouterPath).string(),
                                 reps.data(),
                                 leaves,
                                 dim,
                                 coarse.data(),
                                 parents,
                                 leaf_parent.data());
    stages.add("routers", since(t));
    t = clock_type::now();
    if (c.ivf_lookup) {
        write_ivf_lookup_from_lists(index, (out / ivf_lookup_path).string());
        stages.add("ivf_lookup", since(t));
    }

    // ---- Orders ----
    t = clock_type::now();
    std::vector<uint32_t> ivf_order;
    if (!c.ivf_order.empty()) {
        ivf_order = read_vector<uint32_t>(c.ivf_order);
    } else {
        ivf_order = ivf_leaf_chain(reps.data(), leaf_parent.data(), leaves, dim, c.ivf_chain);
    }
    if (ivf_order.size() != leaves)
        throw std::invalid_argument("the IVF order must list every cluster");
    stages.add("ivf_order", since(t));
    release(reps);
    std::vector<uint32_t> doc_order;
    std::string chain_report = "null";
    if (!c.doc_order.empty()) {
        doc_order = read_vector<uint32_t>(c.doc_order);
    } else {
        t = clock_type::now();
        auto graph = build_knn_graph(doclens, code_ptr, factor_ptr, std::move(means), c.knn);
        stages.add("knn_graph", since(t), graph.log);
        t = clock_type::now();
        if (!c.orders_out.empty()) {
            fs::create_directories(c.orders_out);
            save_npy_u32((fs::path(c.orders_out) / "graph.npy").string(),
                         graph.graph.data(),
                         graph.docs,
                         graph.k);
            save_npy_u32((fs::path(c.orders_out) / "cand.npy").string(),
                         graph.cand.data(),
                         graph.docs,
                         graph.cand_width);
        }
        chain_stats st;
        doc_order = chain_order(graph.graph.data(),
                                graph.docs,
                                graph.k,
                                c.chain_k,
                                graph.cand.data(),
                                graph.cand_width,
                                c.chain_variant,
                                c.chain_seed,
                                &st);
        chain_report = st.json();
        stages.add("doc_order", since(t), chain_report);
    }
    storage::check_order(doc_order, docs, "document");
    storage::check_order(ivf_order, leaves, "IVF");
    // The two orders, stored in the bundle (storage/bundle.hpp: orders/), so that its placement
    // variants can be rebuilt from it; onepass.orders_out gets a further copy.
    const std::string doc_order_path = storage::order_path(
                          "doc", storage::order_name(doc_order, "doc", c.doc_order, "chain")),
                      ivf_order_path = storage::order_path(
                          "ivf", storage::order_name(ivf_order, "ivf", c.ivf_order, c.ivf_chain));
    fs::create_directories(out / "orders");
    write_bytes((out / doc_order_path).string(), doc_order.data(), doc_order.size() * 4);
    write_bytes((out / ivf_order_path).string(), ivf_order.data(), ivf_order.size() * 4);
    if (!c.orders_out.empty()) {
        fs::create_directories(c.orders_out);
        write_bytes((fs::path(c.orders_out) / "doc.order.u32").string(),
                    doc_order.data(),
                    doc_order.size() * 4);
        write_bytes((fs::path(c.orders_out) / "ivf.order.u32").string(),
                    ivf_order.data(),
                    ivf_order.size() * 4);
    }

    // ---- Tiers: each laid out in memory and written in the background while the next is laid
    // out. Spilled residual tiers are laid out and written window by window from the spill. ----
    std::vector<std::unique_ptr<tier_write>> writes;
    auto start_write = [&](const std::string& name,
                           storage::bundle_entry entry,
                           io::byte_buffer image,
                           double layout_s) {
        auto w = std::make_unique<tier_write>();
        w->relative = entry.path;
        w->entry = std::move(entry);
        w->bytes = image.size();
        w->image = std::make_shared<io::byte_buffer>(std::move(image));
        std::vector<std::string> shards;
        for (const auto& root : shard_roots)
            shards.push_back(io::shard_path(root, out_dir, w->relative));
        const std::string path = (out / w->relative).string();
        fs::create_directories(fs::path(path).parent_path());
        auto img = w->image;
        const uint64_t unit = c.stripe_unit;
        w->written = std::async(std::launch::async, [img, path, shards, unit, write_threads] {
            return io::write_striped(path, img->data(), img->size(), shards, unit, write_threads);
        });
        w->crc = std::async(std::launch::async,
                            [img] { return storage::crc32c_bytes(img->data(), img->size(), 16); });
        stages.add(name, layout_s, "{\"bytes\": " + std::to_string(w->bytes) + "}");
        writes.push_back(std::move(w));
    };
    t = clock_type::now();
    {
        auto image = storage::relayout_persisted_ivf_image(packed_ivf_source(index, ivf_identity),
                                                           ivf_order,
                                                           ivf_place.aligned,
                                                           ivf_place.delta,
                                                           ivf_place.factors);
        start_write(
            "ivf",
            {"base/ivf/1bit." + ivf_place.layout + ".bin", "ivf", "1", ivf_place.layout, "ivf"},
            std::move(image),
            since(t));
    }
    // The image is built before start_write is called so that since(t) times it: the order in
    // which a call's arguments are evaluated is unspecified.
    {
        for (auto& w : writes)
            w->settle();  // one tier image in memory at a time
        t = clock_type::now();
        auto image =
            search::flat_image(index, doc_order, flat_options.first, identity, ivf_identity);
        start_write("flat",
                    {"base/flat/1bit." + flat_options.second + ".bin",
                     "flat",
                     "1",
                     flat_options.second,
                     "flat"},
                    std::move(image),
                    since(t));
    }
    for (size_t bits : b.residual_bits) {
        if (spills.count(bits)) {
            for (auto& w : writes)
                w->settle();  // the IVF and flat images are freed before the residual windows
            t = clock_type::now();
            auto& sp = spills.at(bits);
            const std::string tier = "residual" + std::to_string(bits);
            storage::bundle_entry entry{
                "base/residual/" + std::to_string(bits) + "bit.grouped-ordered.bin",
                "residual",
                std::to_string(bits),
                "grouped-ordered",
                tier};
            std::vector<std::string> shards;
            for (const auto& root : shard_roots)
                shards.push_back(io::shard_path(root, out_dir, entry.path));
            const std::string path = (out / entry.path).string();
            fs::create_directories(fs::path(path).parent_path());
            io::striped_writer writer(path, shards, c.stripe_unit, write_threads);
            const uint64_t granule = writer.piece() * std::max<size_t>(1, shards.size());
            const uint64_t window = std::max<uint64_t>(1, c.residual_window / granule) * granule;
            const io::striped_file& view = sp.reader->view();
            const size_t rb = record_bytes(bits);
            auto read = [&view, rb](size_t first_token, size_t tokens, uint8_t* dst) {
                const uint64_t b0 = uint64_t(first_token) * rb, b1 = b0 + uint64_t(tokens) * rb;
                const uint64_t a0 = b0 / 4096 * 4096, a1 = (b1 + 4095) / 4096 * 4096;
                thread_local io::byte_buffer bounce;
                if (bounce.size() < a1 - a0)
                    bounce = io::byte_buffer(std::max<uint64_t>(a1 - a0, uint64_t(1) << 20));
                io::pread_striped(view, bounce.data(), a1 - a0, a0);
                std::memcpy(dst, bounce.data() + (b0 - a0), b1 - b0);
            };
            uint32_t crc = 0;
            uint64_t emitted = 0;
            double write_s = 0;
            auto emit = [&](uint64_t offset, const uint8_t* data, uint64_t bytes) {
                const auto lap = clock_type::now();
                auto part = std::async(std::launch::async, [data, bytes] {
                    return storage::crc32c_bytes(data, bytes, 16);
                });
                writer.write(offset, data, bytes);
                const uint32_t c32 = part.get();
                crc = emitted ? storage::crc32c_combine(crc, c32, bytes) : c32;
                emitted += bytes;
                write_s += since(lap);
            };
            search::residual_stream_stats rs;
            const uint64_t bytes = search::grouped_residual_stream(identity,
                                                                   doclens,
                                                                   dim,
                                                                   bits,
                                                                   &doc_order,
                                                                   window,
                                                                   read,
                                                                   emit,
                                                                   true,
                                                                   &rs,
                                                                   int(c.residual_read_threads));
            writer.finish();
            sp.reader.reset();
            for (const auto& f : sp.shards)
                fs::remove(f);
            fs::remove(sp.path);
            fs::remove(sp.path + ".stripes");
            remove_empty_dir(fs::path(sp.path).parent_path());
            for (const auto& f : sp.shards)
                remove_empty_dir(fs::path(f).parent_path());
            auto w = std::make_unique<tier_write>();
            w->relative = entry.path;
            w->entry = std::move(entry);
            w->bytes = bytes;
            w->seconds = write_s;
            w->crc_value = crc;
            stages.add(
                tier,
                since(t),
                fmt::format("{{\"bytes\": {bytes}, \"streamed\": true, \"window\": {window}, "
                            "\"write_and_crc\": {write_and_crc:g}, \"clear\": {clear:g}, "
                            "\"fill\": {fill:g}, \"emit_wait\": {emit_wait:g}, "
                            "\"read_threads\": {read_threads}}}",
                            "bytes"_a = bytes,
                            "window"_a = window,
                            "write_and_crc"_a = write_s,
                            "clear"_a = rs.clear_s,
                            "fill"_a = rs.fill_s,
                            "emit_wait"_a = rs.emit_wait_s,
                            "read_threads"_a = c.residual_read_threads));
            writes.push_back(std::move(w));
            continue;
        }
        t = clock_type::now();
        auto image = search::grouped_residual_image(
            identity, doclens, dim, bits, &doc_order, residual[bits].data());
        residual.erase(bits);
        const std::string tier = "residual" + std::to_string(bits);
        start_write(tier,
                    {"base/residual/" + std::to_string(bits) + "bit.grouped-ordered.bin",
                     "residual",
                     std::to_string(bits),
                     "grouped-ordered",
                     tier},
                    std::move(image),
                    since(t));
    }
    t = clock_type::now();
    std::string write_report = "{";
    std::map<std::string, std::pair<uint64_t, uint32_t>> known;
    for (size_t i = 0; i < writes.size(); ++i) {
        auto& w = *writes[i];
        w.settle();
        const double seconds = w.seconds;
        known[w.relative] = {w.bytes, w.crc_value};
        fmt::format_to(std::back_inserter(write_report),
                       "{comma}{file}: {{\"seconds\": {seconds:g}, \"gb_per_s\": {gb_per_s:g}}}",
                       "comma"_a = i ? ", " : "",
                       "file"_a = json::quote(w.relative),
                       "seconds"_a = seconds,
                       "gb_per_s"_a = double(w.bytes) / seconds / 1e9);
    }
    write_report += "}";
    stages.add("write_wait", since(t), write_report);

    // ---- Manifest: the files in place_bundle's order ----
    t = clock_type::now();
    auto add_tier = [&](const tier_write& w) {
        const auto& k = known.at(w.relative);
        bundle.add_known(w.entry, k.first, k.second);
    };
    bundle.add({"rotation.bin", "rotation"});
    bundle.add({"documents.bin", "documents"});
    add_tier(*writes[0]);  // ivf
    if (c.ivf_lookup)
        bundle.add({ivf_lookup_path, "ivf_lookup", "", ivf_lookup_layout, "ivf_lookup"});
    if (!b.router_leaves.empty())  // before the RaBitQ routers, as place_bundle lists them
        bundle.add({search::kIvfRouterPath,
                    "router_leaves",
                    "8",
                    search::kIvfRouterLayout,
                    "router_leaves"});
    for (size_t bits : b.router_bits) {
        const std::string tag = "1+" + std::to_string(bits);
        bundle.add(
            {"router/rabitq-" + tag + "bit.bin", "router", tag, "", "router", "rabitq-" + tag});
    }
    for (size_t i = 1; i < writes.size(); ++i)
        add_tier(*writes[i]);  // flat, residual tiers
    // The orders the bundle is laid out in (no tier; search ignores them).
    for (const auto& [what, path] :
         {std::pair{"doc", &doc_order_path}, std::pair{"ivf", &ivf_order_path}})
        bundle.add({*path,
                    storage::order_kind(what),
                    "",
                    fs::path(*path).stem().string().substr(std::string(what).size() + 1)});
    const std::string build = fmt::format(
        "{{\n"
        "  \"created\": {created}, \"tool\": \"mars_build --onepass\", \"command\": {command},\n"
        "  \"config\": {config},\n"
        "  \"partition\": {partition},\n"
        "  \"stripe\": {{\"unit\": {stripe_unit}, \"roots\": {roots}}},\n"
        "  \"orders\": {{\"doc\": {doc_order}, \"ivf\": {ivf_order}}},\n"
        "  \"stages\": {stages},\n"
        "  \"seconds\": {seconds:g}, \"peak_rss_gib\": {peak_rss_gib:g}\n"
        "}}",
        "created"_a = json::quote(storage::utc_timestamp()),
        "command"_a = json::quote(command),
        "config"_a = to_json(c),
        "partition"_a = partition_report,
        "stripe_unit"_a = c.stripe_unit,
        "roots"_a = shard_roots.size(),
        "doc_order"_a = json::quote(doc_order_path),
        "ivf_order"_a = json::quote(ivf_order_path),
        "stages"_a = stages.json(),
        "seconds"_a = since(started),
        "peak_rss_gib"_a = memory_gib().second);
    bundle.publish({d, dim, n, docs, leaves}, build);
    print_stderr(
        "[mars_build --onepass] bundle {bundle} in {seconds:g} s (manifest {manifest:g} s), "
        "peak {peak:g} GiB",
        "bundle"_a = out_dir,
        "seconds"_a = since(started),
        "manifest"_a = since(t),
        "peak"_a = memory_gib().second);
}
}  // namespace mars::construction
