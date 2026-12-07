#pragma once
// The bundle a build writes (construction/onepass_build.hpp): the only part of mars_build that
// touches the bundle directory. It writes the small files (rotation, documents, router, orders),
// each tier image striped over the shard roots in the background (one image in memory at a time:
// settle() waits for the writes and frees the images), the residual planes window by window from
// the residual spill, and finally the manifest with every file's size and CRC32C.
#include <memory>
#include <string>
#include <vector>
#include "construction/build_spill.hpp"
#include "construction/build_stages.hpp"
#include "storage/bundle.hpp"

namespace mars::construction {
class bundle_output {
public:
    // Refuses a directory that already holds a manifest. `hash`: record CRC32C hashes.
    bundle_output(const build_place& place, bool hash);
    ~bundle_output();
    bundle_output(const bundle_output&) = delete;
    bundle_output& operator=(const bundle_output&) = delete;

    // rotation.bin (the index header and the rotator), documents.bin (a copy of the document
    // lengths) and the int8 IVF router.
    void write_small_files(const corpus& input,
                           const rabitq::Rotator<float>& rotator,
                           const std::string& doclens_path,
                           const leaf_partition& partition);
    // orders/doc.<name>.u32 and orders/ivf.<name>.u32, named from the configuration (given or
    // chain); the bundle can be rebuilt byte for byte from them.
    void write_orders(const build_config& config,
                      const std::vector<uint32_t>& doc_order,
                      const std::vector<uint32_t>& ivf_order);
    // The IVF tier (ivf) and the flat tier (flat) from their images, written in the background.
    // Records the stage with `layout_s`, the time the image took.
    void start_ivf(io::byte_buffer image, double layout_s, stage_records& stages);
    void start_flat(io::byte_buffer image, double layout_s, stage_records& stages);
    // Waits for the background writes and frees their images.
    void settle();
    // The residual's high or low plane (tier residual_hi or residual_lo), laid out window by window
    // in document order from the residual spill and written as it goes. Records the stage.
    void write_residual_plane(bool high,
                              const residual_spill& spill,
                              const built_index& index,
                              const corpus& input,
                              const std::vector<uint32_t>& doc_order,
                              uint64_t window,
                              stage_records& stages);
    // Waits for every write (the write_wait stage) and publishes the manifest with the build
    // record (configuration, partition report, stripe, orders, stages, seconds, peak memory).
    void publish(const corpus& input,
                 size_t leaves,
                 const build_config& config,
                 const std::string& command,
                 const std::string& partition_report,
                 stage_records& stages,
                 build_clock::time_point started);

private:
    struct tier_write;
    void start_tier(const std::string& name,
                    storage::bundle_entry entry,
                    io::byte_buffer image,
                    double layout_s,
                    stage_records& stages);

    const build_place& place_;
    storage::bundle_writer bundle_;
    std::vector<std::unique_ptr<tier_write>> writes_;  // ivf, flat, residual_hi, residual_lo
    std::string doc_order_path_, ivf_order_path_;
};
}  // namespace mars::construction
