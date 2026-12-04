#pragma once
#include <memory>
#include <vector>
#include "config/settings.hpp"
#include "io/aligned_buffer_pool.hpp"
#include "storage/persisted_ivf.hpp"

namespace mars::storage {
// The IVF partition loader: reads the buckets a query probes from the persisted IVF on SSD on its
// own pread threads, while the compute workers take() loaded buckets as they arrive. One query at
// a time. The file must outlive this object. begin(), begin_stream(), close(), wait_loaded() and
// finish() are for the coordinator thread only; take() and add() may be called concurrently.
class partition_prefetch {
public:
    // A loaded bucket: its position in the query's bucket list, the buffer that holds it (shared
    // by the buckets of a coalesced read), its view, and its id.
    struct item {
        size_t ordinal = 0;
        std::shared_ptr<io::aligned_buffer> owner;
        ivf_cluster_view view;
        size_t cid = 0;
    };

    // Per-read timeline (partition_settings::fetch_trace): the read's size, its buckets, and the
    // first and last take() of those buckets by compute workers, in ms since begin().
    struct read_trace {
        size_t bytes = 0, members = 0;
        double first_take_ms = -1, last_take_ms = -1;
    };

    // One query's counters. Bytes are counted per bucket read on its own (independent), as the
    // union of those reads (unique), and as planned after coalescing (planned).
    struct counters {
        size_t reads = 0, read_bytes = 0, peak_ready = 0, independent_bytes = 0, unique_bytes = 0,
               planned_bytes = 0, planned_reads = 0;
        double load_span_ms = 0, load_work_ms = 0, wait_work_ms = 0, plan_ms = 0;
        io::aligned_buffer_pool::counters pool;
        std::vector<read_trace> trace;
    };

    // `partition`: reader threads (io_workers), coalescing (coalesce_bytes: 0 disables it, else
    // touching extents merge into reads of at most this size; gap_bytes) and the read timeline
    // (fetch_trace).
    partition_prefetch(const persisted_ivf&, const partition_settings& partition);
    ~partition_prefetch();
    // Starts a query that loads `clusters`.
    void begin(const std::vector<size_t>& clusters);
    // Streaming: begin_stream() starts an open query, add() (thread-safe) plans and submits the
    // buckets not yet added, and close() ends it. Ordinals follow submission order, and take()
    // reports each item's bucket.
    void begin_stream();
    void add(const std::vector<size_t>& clusters);
    void close();
    // Waits until every bucket is loaded (the load-all barrier). The ready items keep their
    // buffers until compute takes them.
    void wait_loaded();
    // The next loaded bucket, in completion order; blocks until one is ready. Throws once the
    // query is exhausted, cancelled or failed.
    item take();
    // Ends the query: waits for the reads in flight. cancel discards work not yet started.
    void finish(bool cancel = false);
    counters stats() const;

private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}  // namespace mars::storage
