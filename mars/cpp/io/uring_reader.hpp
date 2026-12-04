#pragma once
// uring_reader: one io_uring ring for O_DIRECT reads, owned by one thread. Reads are admitted up
// to a depth and a byte budget, batched into submissions, and returned as tagged completions.
// Optional ring features (uring_flag) are requested explicitly and never silently dropped.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace mars {
struct uring_settings;
}

namespace mars::io {
// Optional ring features. Each one is requested explicitly; a kernel that rejects a requested
// feature fails construction rather than silently running a different configuration.
enum uring_flag : unsigned {
    uring_single_issuer = 1u << 0,  // IORING_SETUP_SINGLE_ISSUER
    uring_defer_taskrun = 1u << 1,  // IORING_SETUP_DEFER_TASKRUN (needs single_issuer)
    uring_coop_taskrun = 1u << 2,   // IORING_SETUP_COOP_TASKRUN
    uring_sqpoll = 1u << 3,         // IORING_SETUP_SQPOLL kernel submission thread
    uring_fixed_file = 1u << 4,     // registered descriptors (see register_file)
    uring_fixed_buffers = 1u << 5,  // registered destination buffers (see fixed_buffer)
    // IORING_SETUP_IOPOLL: completions are polled from the device (NVMe poll queues,
    // nvme.poll_queues > 0; O_DIRECT reads only). wait() polls; try_pop() sees them only with
    // sqpoll, whose kernel thread does the polling.
    uring_iopoll = 1u << 6,
    // NVMe passthrough: reads on files of an NVMe namespace become NVMe read commands on its
    // generic device /dev/ngXnY (IORING_OP_URING_CMD) at the file's physical blocks (FIEMAP),
    // bypassing the file system and the block layer. Reads that cross a file extent or exceed the
    // device's largest transfer fall back to ordinary reads. Needs access to /dev/ngXnY: without
    // CAP_SYS_ADMIN, read-write access (see open_nvme_target).
    uring_passthrough = 1u << 7,
};

// A ring's limits and features. depth: most reads in flight; bytes: most bytes in flight (one
// larger read is still admitted when the ring is empty); batch: queued reads that trigger a
// submission.
struct uring_options {
    size_t depth = 32, bytes = 8 * 1024 * 1024, batch = 8;
    unsigned flags = 0;
    int sq_cpu = -1;  // SQPOLL thread CPU; -1 leaves it unbound
    // SQPOLL thread sharing: -1 gives the ring its own kernel thread; g >= 0 attaches it
    // (IORING_SETUP_ATTACH_WQ) to the process's shared thread g, created on first use with sq_cpu
    // and sq_idle_ms and kept for the life of the process.
    int sq_group = -1;
    unsigned sq_idle_ms = 1000;  // SQPOLL idle time before the thread sleeps
    bool timing = true;          // per-request elapsed_ms (two clock reads)
    unsigned spin_us = 0;        // poll the completion queue this long before sleeping
};

// Destination registration hint for uring_fixed_buffers. `slot` must identify the memory
// [base, base + capacity) for as long as the reader lives; the aligned buffer pool's buffer id
// qualifies, since its buffers are freed only with the pool. Slots beyond the table, and memory
// the kernel refuses to pin, fall back to ordinary reads and are counted.
struct fixed_buffer {
    uint32_t slot = 0;
    void* base = nullptr;
    size_t capacity = 0;
};

// Parses a comma-separated list such as "single_issuer,defer_taskrun,fixed_file".
// "none" or an empty string gives 0; unknown names throw std::invalid_argument.
unsigned parse_uring_flags(const std::string&);
// The flags as parse_uring_flags reads them ("none" for 0).
std::string format_uring_flags(unsigned);
// `base` with the settings that are set applied: the depth (MARS_URING_DEPTH, which also caps
// the batch) and the flags (MARS_URING_FLAGS). With sqpoll, every ring joins the process's one
// shared SQPOLL thread (sq_group 0).
uring_options apply_uring_settings(uring_options base, const uring_settings& settings);

// Single-owner interface: one thread drives the reader (a single-issuer ring is enabled by the
// first thread that submits). The caller keeps every fd open until its reads are drained. Each
// read holds its destination's owner until its completion is returned, errors included, and the
// destructor waits for every read in flight.
class uring_reader {
public:
    // A finished read: the caller's tag, the bytes requested, the result (bytes read or -errno),
    // the time from enqueue to completion (with options.timing), and the destination's owner.
    struct completion {
        size_t tag = 0, bytes = 0;
        int result = 0;
        double elapsed_ms = 0;
        std::shared_ptr<void> owner;
    };

    struct counters {
        size_t submitted = 0, completed = 0, submit_calls = 0, peak_requests = 0, peak_bytes = 0,
               oversized = 0, wait_calls = 0, fixed_reads = 0, fixed_registrations = 0,
               fixed_fallbacks = 0, spin_hits = 0, passthrough_reads = 0, passthrough_fallbacks = 0;
    };

    explicit uring_reader(uring_options = {});
    ~uring_reader();
    // With uring_fixed_file, reads on `fd` use a registered slot. The caller keeps `fd` open for
    // the reader's lifetime. Returns false (reads stay unregistered) when the flag is off or the
    // table is full.
    bool register_file(int fd);
    // Whether a read of `bytes` is admitted now: below the depth and within the byte budget.
    bool can_submit(size_t bytes) const;
    // Queues one read of `bytes` at `offset` of `fd` into `buffer`; `owner` keeps the buffer
    // alive until the completion is returned. Submits once `batch` reads are queued. Throws
    // std::invalid_argument when the read is not admitted or has no destination.
    void enqueue(int fd,
                 void* buffer,
                 size_t bytes,
                 uint64_t offset,
                 size_t tag,
                 std::shared_ptr<void> owner,
                 const fixed_buffer* fixed = nullptr);
    // Submits every queued read.
    void flush();
    // wait() returns an already-posted completion without a system call, or submits the queued
    // reads and blocks in one call; try_pop() never blocks.
    completion wait();
    bool try_pop(completion&);
    // Reads queued or submitted whose completion has not been returned.
    size_t outstanding() const;
    // Reads queued or submitted whose completion is not yet posted (outstanding minus posted).
    size_t in_device() const;
    // With uring_iopoll: reaps finished reads into the completion queue without blocking, which
    // releases their device tags (a polled read holds its tag until its ring is polled). No-op
    // otherwise.
    void poll();
    // Shared SQPOLL threads created so far and rings attached to them (process-wide).
    static size_t shared_sq_threads();
    static size_t shared_sq_rings();
    counters stats() const;
    void reset_stats();

    // Totals over every reader of the process since it started: reads submitted, as NVMe
    // passthrough commands or as fallbacks to ordinary reads, and into registered buffers or not;
    // the most requests one ring held at once; rings created and the deepest ring.
    struct process_counters {
        size_t submitted = 0, passthrough_reads = 0, passthrough_fallbacks = 0, peak_requests = 0,
               rings = 0, deepest_ring = 0, fixed_reads = 0, fixed_fallbacks = 0,
               fixed_registrations = 0;
    };

    static process_counters process_totals();
    // Total time the calling thread has spent in wait() with no completion ready.
    static double thread_blocked_ms();
    const uring_options& options() const;

private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}  // namespace mars::io
