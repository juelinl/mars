// The bundle a build writes (construction/build_output.hpp).
#include "construction/build_output.hpp"
#include <fmt/format.h>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <stdexcept>
#include "core/doc_format.hpp"
#include "core/json.hpp"
#include "core/print.hpp"
#include "search/stages/rerank/residual_store.hpp"
#include "search/stages/routing/ivf_router_builder.hpp"

namespace fs = std::filesystem;
using namespace fmt::literals;

namespace mars::construction {
namespace {
void write_bytes(const std::string& path, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), std::streamsize(bytes));
    if (!out)
        throw std::runtime_error("cannot write " + path);
}
}  // namespace

// A tier file: written in the background from its image (the striped or plain write and the
// CRC32C of the image), or already written window by window (the residual planes).
struct bundle_output::tier_write {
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

bundle_output::bundle_output(const build_place& place, bool hash)
    : place_(place), bundle_(place.out.string()) {
    bundle_.record_hashes(hash);
}

bundle_output::~bundle_output() {
    for (auto& pending : writes_)  // a failed build still joins its writers before unwinding
        try {
            pending->settle();
        } catch (...) {
        }
}

void bundle_output::write_small_files(const corpus& input,
                                      const rabitq::Rotator<float>& rot,
                                      const std::string& doclens_path,
                                      const leaf_partition& partition) {
    fs::create_directories(place_.out / "router");
    fs::create_directories(place_.out / "base/ivf");
    {
        const std::string path = place_.path("rotation.bin");
        std::ofstream meminfo(path, std::ios::binary);
        doc_format::write_header(meminfo,
                                 {input.num_tokens,
                                  input.dim,
                                  partition.leaf_count(),
                                  4,
                                  input.padded_dim,
                                  rabitq::RotatorType::FhtKacRotator},
                                 path);
        doc_format::save_rotator(meminfo, rot, path);
        if (!meminfo)
            throw std::runtime_error("cannot write " + path);
    }
    fs::copy_file(doclens_path, place_.out / "documents.bin");
    search::build_ivf_router(place_.path(search::kIvfRouterPath),
                             partition.leaves.data(),
                             partition.leaf_count(),
                             input.padded_dim,
                             partition.coarse.data(),
                             partition.coarse.size() / input.padded_dim,
                             partition.leaf_parent.data());
}

void bundle_output::write_orders(const build_config& config,
                                 const std::vector<uint32_t>& doc_order,
                                 const std::vector<uint32_t>& ivf_order) {
    doc_order_path_ = storage::order_path(
        "doc", storage::order_name(doc_order, "doc", config.doc_order, "chain"));
    ivf_order_path_ = storage::order_path(
        "ivf", storage::order_name(ivf_order, "ivf", config.ivf_order, "chain"));
    fs::create_directories(place_.out / "orders");
    write_bytes(place_.path(doc_order_path_), doc_order.data(), doc_order.size() * 4);
    write_bytes(place_.path(ivf_order_path_), ivf_order.data(), ivf_order.size() * 4);
}

void bundle_output::start_tier(const std::string& name,
                               storage::bundle_entry entry,
                               io::byte_buffer image,
                               double layout_s,
                               stage_records& stages) {
    auto pending = std::make_unique<tier_write>();
    pending->bytes = image.size();
    pending->image = std::make_shared<io::byte_buffer>(std::move(image));
    const auto shards = place_.shards(entry.path);
    const std::string path = place_.path(entry.path);
    fs::create_directories(fs::path(path).parent_path());
    pending->entry = std::move(entry);
    auto img = pending->image;
    const uint64_t unit = place_.stripe_unit;
    const size_t threads = place_.write_threads;
    pending->written = std::async(std::launch::async, [img, path, shards, unit, threads] {
        return io::write_striped(path, img->data(), img->size(), shards, unit, threads);
    });
    pending->crc = std::async(
        std::launch::async, [img] { return storage::crc32c_bytes(img->data(), img->size(), 16); });
    stages.add(name, layout_s, "{\"bytes\": " + std::to_string(pending->bytes) + "}");
    writes_.push_back(std::move(pending));
}

void bundle_output::start_ivf(io::byte_buffer image, double layout_s, stage_records& stages) {
    start_tier("ivf",
               {"base/ivf/1bit." + std::string(kIvfLayout) + ".bin", "ivf", "1", kIvfLayout, "ivf"},
               std::move(image),
               layout_s,
               stages);
}

void bundle_output::start_flat(io::byte_buffer image, double layout_s, stage_records& stages) {
    const std::string layout = std::string(kFlatLayout) + "-ordered";
    start_tier("flat",
               {"base/flat/1bit." + layout + ".bin", "flat", "1", layout, "flat"},
               std::move(image),
               layout_s,
               stages);
}

void bundle_output::settle() {
    for (auto& pending : writes_)
        pending->settle();
}

void bundle_output::write_residual_plane(bool high,
                                         const residual_spill& spill,
                                         const built_index& index,
                                         const corpus& input,
                                         const std::vector<uint32_t>& doc_order,
                                         uint64_t residual_window,
                                         stage_records& stages) {
    const auto t = build_clock::now();
    const std::string name = high ? "hi" : "lo", tier = "residual_" + name;
    storage::bundle_entry entry{"base/residual/8bit-" + name + ".grouped-ordered.bin",
                                "residual",
                                "4",
                                "grouped-ordered",
                                tier};
    const auto shards = place_.shards(entry.path);
    const std::string path = place_.path(entry.path);
    fs::create_directories(fs::path(path).parent_path());
    io::striped_writer writer(path, shards, place_.stripe_unit, place_.write_threads);
    const uint64_t granule = writer.piece() * std::max<size_t>(1, shards.size());
    const uint64_t window = std::max<uint64_t>(1, residual_window / granule) * granule;
    const size_t record_bytes = spill.record_bytes(), dim = input.padded_dim;
    auto read = [&](size_t first_token, size_t tokens, uint8_t* dst) {
        thread_local std::vector<uint8_t> records;
        records.resize(tokens * record_bytes);
        spill.read(first_token, tokens, records.data());
        search::residual_plane_records(records.data(), tokens, dim, high, dst);
    };
    uint32_t crc = 0;
    uint64_t emitted = 0;
    double write_s = 0;
    auto emit = [&](uint64_t offset, const uint8_t* data, uint64_t bytes) {
        const auto lap = build_clock::now();
        auto part = std::async(std::launch::async,
                               [data, bytes] { return storage::crc32c_bytes(data, bytes, 16); });
        writer.write(offset, data, bytes);
        const uint32_t c32 = part.get();
        crc = emitted ? storage::crc32c_combine(crc, c32, bytes) : c32;
        emitted += bytes;
        write_s += seconds_since(lap);
    };
    // The low plane holds codes only (its scales are the high plane's / 16).
    search::residual_stream_stats stream_stats;
    const uint64_t bytes = search::grouped_residual_stream(index.identity,
                                                           input.document_lengths,
                                                           dim,
                                                           4,
                                                           &doc_order,
                                                           window,
                                                           read,
                                                           emit,
                                                           high,
                                                           &stream_stats);
    writer.finish();
    auto pending = std::make_unique<tier_write>();
    pending->entry = std::move(entry);
    pending->bytes = bytes;
    pending->seconds = write_s;
    pending->crc_value = crc;
    stages.add(tier,
               seconds_since(t),
               fmt::format("{{\"bytes\": {bytes}, \"window\": {window}, "
                           "\"write_and_crc\": {write_and_crc:g}, \"clear\": {clear:g}, "
                           "\"fill\": {fill:g}, \"emit_wait\": {emit_wait:g}}}",
                           "bytes"_a = bytes,
                           "window"_a = window,
                           "write_and_crc"_a = write_s,
                           "clear"_a = stream_stats.clear_seconds,
                           "fill"_a = stream_stats.fill_seconds,
                           "emit_wait"_a = stream_stats.emit_wait_seconds));
    writes_.push_back(std::move(pending));
}

void bundle_output::publish(const corpus& input,
                            size_t leaves,
                            const build_config& config,
                            const std::string& command,
                            const std::string& partition_report,
                            stage_records& stages,
                            build_clock::time_point started) {
    auto t = build_clock::now();
    std::string write_report = "{";
    std::map<std::string, std::pair<uint64_t, uint32_t>> known;
    for (size_t i = 0; i < writes_.size(); ++i) {
        auto& pending = *writes_[i];
        pending.settle();
        known[pending.entry.path] = {pending.bytes, pending.crc_value};
        fmt::format_to(std::back_inserter(write_report),
                       "{comma}{file}: {{\"seconds\": {seconds:g}, \"gb_per_s\": {gb_per_s:g}}}",
                       "comma"_a = i ? ", " : "",
                       "file"_a = json::quote(pending.entry.path),
                       "seconds"_a = pending.seconds,
                       "gb_per_s"_a = double(pending.bytes) / pending.seconds / 1e9);
    }
    write_report += "}";
    stages.add("write_wait", seconds_since(t), write_report);
    t = build_clock::now();
    auto add_tier = [&](const tier_write& pending) {
        const auto& k = known.at(pending.entry.path);
        bundle_.add_known(pending.entry, k.first, k.second);
    };
    bundle_.add({"rotation.bin", "rotation"});
    bundle_.add({"documents.bin", "documents"});
    add_tier(*writes_[0]);  // ivf
    bundle_.add(
        {search::kIvfRouterPath, "router_leaves", "8", search::kIvfRouterLayout, "router_leaves"});
    for (size_t i = 1; i < writes_.size(); ++i)
        add_tier(*writes_[i]);  // flat, residual planes
    // The orders the bundle is laid out in (no tier; search ignores them).
    for (const auto& [what, path] :
         {std::pair{"doc", &doc_order_path_}, std::pair{"ivf", &ivf_order_path_}})
        bundle_.add({*path,
                     storage::order_kind(what),
                     "",
                     fs::path(*path).stem().string().substr(std::string(what).size() + 1)});
    const std::string build = fmt::format(
        "{{\n"
        "  \"created\": {created}, \"tool\": \"mars_build\", \"command\": {command},\n"
        "  \"config\": {config},\n"
        "  \"partition\": {partition},\n"
        "  \"stripe\": {{\"unit\": {stripe_unit}, \"roots\": {roots}}},\n"
        "  \"orders\": {{\"doc\": {doc_order}, \"ivf\": {ivf_order}}},\n"
        "  \"stages\": {stages},\n"
        "  \"seconds\": {seconds:g}, \"peak_rss_gib\": {peak_rss_gib:g}\n"
        "}}",
        "created"_a = json::quote(storage::utc_timestamp()),
        "command"_a = json::quote(command),
        "config"_a = to_json(config),
        "partition"_a = partition_report,
        "stripe_unit"_a = place_.stripe_unit,
        "roots"_a = place_.roots.size(),
        "doc_order"_a = json::quote(doc_order_path_),
        "ivf_order"_a = json::quote(ivf_order_path_),
        "stages"_a = stages.json(),
        "seconds"_a = seconds_since(started),
        "peak_rss_gib"_a = memory_gib().second);
    bundle_.publish({input.dim, input.padded_dim, input.num_tokens, input.documents(), leaves},
                    build);
    print_stderr(
        "[mars_build] bundle {bundle} in {seconds:g} s (manifest {manifest:g} s), "
        "peak {peak:g} GiB",
        "bundle"_a = place_.out.string(),
        "seconds"_a = seconds_since(started),
        "manifest"_a = seconds_since(t),
        "peak"_a = memory_gib().second);
}
}  // namespace mars::construction
