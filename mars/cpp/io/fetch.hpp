#pragma once
// Record fetch for the SSD tiers. A tier (IVF buckets, flat records or residual records)
// describes one stage's reads as page-aligned O_DIRECT extents plus a callback that consumes
// each record. The fetch mode (disk_settings::fetch_backend) decides how they are read:
//
//   pread   each worker reads its records with blocking pread(2) and consumes each one after
//           its read.
//   inline  each worker keeps up to the ring depth of reads in flight on its own io_uring ring
//           and consumes records as they complete. A freed slot is refilled by one
//           submit-and-wait system call per record. mars_search --io sync uses this mode.
//   stream  each worker reads its records in chunks of fetch_config::chunk. Chunks c + 1 ..
//           c + ahead are submitted, without waiting, before chunk c is consumed, so one
//           submission and usually no sleep cover a whole chunk.
//   cross   a stage's reads are submitted all at once (fetch_job::submit) and consumed later
//           (fetch_job::consume), after the team has computed another query's stage. This is
//           the cross-query pipeline (search::disk_query, search/schedule/schedule.hpp) of
//           mars_search --io pipeline. A synchronous stage read in this mode runs as stream.
//
// io_uring is always built (vendored liburing); a ring the kernel rejects fails explicitly.
// With coalescing (disk_settings::coalesce_reads), every mode merges extents whose pages touch,
// or lie at most coalesce_gap_bytes apart, into one read.
//
// A tier's reads are configured by a fetch_config, which its owner builds once from the typed
// settings (fetch_config_from). Nothing here reads the process-wide settings.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include "config/settings.hpp"
#include "io/striped_file.hpp"

namespace mars::exec {
class team;
}

namespace mars::io {
enum class fetch_mode {
    pread,
    inline_ring,
    stream,
    cross
};
const char* fetch_mode_name(fetch_mode mode);  // pread | inline | stream | cross

// How one tier reads.
struct fetch_config {
    fetch_mode mode = fetch_mode::inline_ring;
    bool coalesce = false;    // merge reads whose pages touch
    size_t coalesce_gap = 0;  // ... or lie at most this many bytes apart (a multiple of 512)
    size_t align = 0;         // O_DIRECT read granularity; 0 = the file's (direct_align)
    size_t chunk = 16;        // stream: records per chunk
    size_t ahead = 1;         // stream: chunks submitted ahead of the one consumed
    // inline, when records are consumed as they arrive and no record pointers are kept
    // (fetch_batch with overlap and no `records`): a worker reads through a reused window of this
    // many bytes, at least its largest read, instead of a buffer for all of the stage's reads.
    // A read's space is reused once it and every earlier read are consumed. One window per
    // worker serves every slot, since its reads are consumed before fetch_batch returns.
    // 0 = a buffer for the whole stage.
    size_t window_bytes = size_t(2) << 20;
    uring_settings uring;  // the io_uring modes' ring options
};

// The tiers' read configuration from the settings (the same for every tier).
fetch_config fetch_config_from(const settings& s);
// The O_DIRECT read granularity for `fd`: `requested` (512 .. 4096) when nonzero, else the
// file's direct-I/O offset alignment (statx, or the device's logical block size from sysfs)
// when it is a power of two in 512 .. 4096, else 4096.
size_t direct_align(int fd, size_t requested = 0);

// Whether `mode` reads on the stage's own team (the io_uring modes) rather than on reader threads.
inline bool reads_on_team(fetch_mode mode) {
    return mode == fetch_mode::inline_ring || mode == fetch_mode::stream ||
           mode == fetch_mode::cross;
}

// One O_DIRECT read, aligned to 512 bytes or more; the item's data starts `skip` bytes in.
// bytes == 0 means nothing to read (the item is still consumed, with nullptr).
struct fetch_extent {
    uint64_t start = 0;
    size_t bytes = 0, skip = 0;
};

// Rounds [offset, offset + bytes) out to `align`: the read, and the data's skip in it.
fetch_extent aligned_extent(uint64_t offset, size_t bytes, size_t align);

// One stage read's timing. fetch_ms: the slowest worker's time until its reads completed;
// compute_ms: the slowest worker's time in the consumer; span_ms: the whole call.
struct fetch_timing {
    double fetch_ms = 0, compute_ms = 0, span_ms = 0;
    double blocked_ms =
        0;  // summed worker time waiting with no read completed (idle; io_uring paths)
    size_t reads = 0, bytes = 0;  // reads issued (after coalescing) and their bytes
};

// Reads that merge extents whose byte ranges touch, overlap or lie at most gap_bytes apart (a
// multiple of 512), for placements that put a query's documents near each other. reads[g]
// covers the extents order[first[g]] .. order[first[g + 1] - 1] (indices into the input,
// sorted by start); an extent's data starts at (start - reads[g].start) + skip inside read g.
// Empty extents are left out.
struct coalesced_reads {
    std::vector<fetch_extent> reads;
    std::vector<size_t> order, first;
};

coalesced_reads coalesce_extents(const std::vector<fetch_extent>& extents, size_t gap_bytes);
// Read buffers, one arena per slot and worker: data read into a slot stays valid until the next
// read into the same slot on the same team. The cross-query pipeline rotates queries over three
// flat, two residual and two IVF slots, because a query's reads are in flight while the previous
// queries' records are still in use. With progressive reranking it rotates over four residual
// slots, since a query's high-plane reads and the previous query's low-plane reads are in flight
// at once.
enum class fetch_slot : unsigned {
    flat = 0,
    flat_alt = 1,
    residual = 2,
    ivf = 3,
    flat_alt2 = 4,
    residual_alt = 5,
    ivf_alt = 6,
    residual_alt2 = 7,
    residual_alt3 = 8
};
// consume(item, data, worker): `item` indexes the extents, `data` is nullptr for an empty item,
// and `worker` is the team worker that consumes it.
using fetch_consumer = std::function<void(size_t, const uint8_t*, size_t)>;
// One stage read on `team` in config.mode (pread, inline or stream; cross reads as stream).
// Reads go to workers by load (the records they carry), and each worker consumes the records it
// read. With inline and overlap == false, a worker finishes all its reads before it consumes
// any (an ablation). If `records` is given, (*records)[i] receives item i's data pointer.
// `file` is one file or striped over drives (io/striped_file.hpp): a read that crosses stripe
// units is sent as one piece per unit, and its items are consumed once every piece completed.
void fetch_batch(const exec::team& team,
                 const striped_file& file,
                 const std::vector<fetch_extent>& extents,
                 fetch_slot slot,
                 const fetch_config& config,
                 bool overlap,
                 const fetch_consumer& consume,
                 fetch_timing* timing = nullptr,
                 std::vector<const uint8_t*>* records = nullptr);

// A stage read split in two (cross mode): submit() queues every read on the workers' rings for
// `slot` and returns without waiting; consume() waits for whatever is still in flight and
// consumes every item, as fetch_batch does. Both calls must use the same team; other team calls
// may run in between.
class fetch_job {
public:
    fetch_job();
    ~fetch_job();
    fetch_job(fetch_job&&) noexcept;
    fetch_job& operator=(fetch_job&&) noexcept;
    void submit(const exec::team& team,
                const striped_file& file,
                std::vector<fetch_extent> extents,
                fetch_slot slot,
                const fetch_config& config);
    void consume(const exec::team& team,
                 const fetch_consumer& consume,
                 fetch_timing* timing = nullptr,
                 std::vector<const uint8_t*>* records = nullptr);
    bool submitted() const;

private:
    struct impl;
    std::unique_ptr<impl> state_;
};

// Reads added a few at a time by the workers of a running team region and consumed together
// afterwards: progressive reranking's early low-plane reads, sent while the high plane is still
// arriving.
//   begin()    outside a region: gives each worker an arena of `capacity` bytes in `slot`; no
//              read of that slot may be in flight.
//   add()      inside a region, on worker `worker` (whose ring may hold other slots' reads):
//              queues the reads of `extents` on that worker's ring and submits them without
//              waiting. All or nothing: returns false when they do not fit in the arena.
//   consume()  outside a region: waits for every added read and consumes each item on the
//              worker that added it, as consume(ids[i], data, worker); data is nullptr for an
//              empty extent.
class fetch_trickle {
public:
    fetch_trickle();
    ~fetch_trickle();
    fetch_trickle(fetch_trickle&&) noexcept;
    fetch_trickle& operator=(fetch_trickle&&) noexcept;
    void begin(const exec::team& team,
               const striped_file& file,
               fetch_slot slot,
               const fetch_config& config,
               size_t capacity);
    bool add(const exec::team& team,
             size_t worker,
             const std::vector<fetch_extent>& extents,
             const std::vector<size_t>& ids);
    void consume(const exec::team& team,
                 const fetch_consumer& consume,
                 fetch_timing* timing = nullptr);
    bool begun() const;

private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}  // namespace mars::io
