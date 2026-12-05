#pragma once
// The fetch machinery shared by fetch_batch (fetch.cpp) and fetch_job / fetch_trickle
// (fetch_job.cpp): each worker's io_uring rings, which serve every read slot, its arenas, and what
// one stage reads (read_plan). Internal to io/. Everything is inline so that the per-read helpers
// stay inlined in every read loop.
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <xmmintrin.h>
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include "exec/team.hpp"
#include "io/fetch.hpp"
#include "io/uring_reader.hpp"

namespace mars::io::fetch_detail {
constexpr size_t kPageBytes = 4096, kSlotCount = 9;
using clock = std::chrono::steady_clock;

inline double ms_since(clock::time_point start) {
    return std::chrono::duration<double, std::milli>(clock::now() - start).count();
}

// A worker's io_uring ring, which serves every read of the worker. (Per-drive rings with shared
// SQPOLL threads, mars_search --drive-rings, were removed in 2026-11.)
class ring_set {
public:
    explicit ring_set(uring_options options)
        : base_(options), ring_(std::make_unique<uring_reader>(options)) {}

    // The ring for reads of `fd`: the one ring.
    uring_reader& for_fd(int) { return *ring_; }

    bool can_submit(size_t bytes) const { return ring_->can_submit(bytes); }

    void flush() { ring_->flush(); }

    uring_reader::completion wait() { return ring_->wait(); }

    size_t outstanding() const { return ring_->outstanding(); }

    size_t in_device() const { return ring_->in_device(); }

    const uring_options& options() const { return base_; }

private:
    uring_options base_;
    std::unique_ptr<uring_reader> ring_;
};

// A worker's rings and read arenas (team scratch, kept across calls). The rings serve every slot:
// a read's tag carries its slot, and a completion that arrives while the worker waits for another
// slot is stashed for that slot's consumer. Without per-drive rings, the single ring is what makes
// IOPOLL safe: any wait polls all of the worker's reads. With one ring per slot, a worker waiting
// on one ring would leave the others unpolled and could hang.
struct worker_fetch {
    struct arena {
        std::shared_ptr<uint8_t> data;
        size_t capacity = 0;
    };

    std::unique_ptr<ring_set> ring;
    std::array<arena, kSlotCount> arenas;
    // Windowed inline reads (fetch_config::window_bytes) of every slot. Such a read is consumed
    // before its fetch_batch returns, so stages that read one after another share one window.
    arena window;
    std::array<size_t, kSlotCount>
        in_flight{};  // reads of the slot submitted, completion not yet received
    std::array<std::vector<uring_reader::completion>, kSlotCount>
        stash;  // received, not yet consumed

    size_t outstanding(fetch_slot slot) const {
        return in_flight[size_t(slot)] + stash[size_t(slot)].size();
    }
};

// A read's tag: its slot in the high 16 bits, its index within the stage's reads below.
constexpr unsigned kTagSlotShift = 48;

inline size_t tag_of(fetch_slot slot, size_t read_index) {
    return (size_t(slot) << kTagSlotShift) | read_index;
}

inline size_t index_of(size_t tag) {
    return tag & ((size_t(1) << kTagSlotShift) - 1);
}

inline fetch_slot slot_of(size_t tag) {
    return fetch_slot(tag >> kTagSlotShift);
}

// Reads in flight per stage (slot): at least uring_settings::depth (default 256) and at most
// max_depth (default 512). Reads beyond the limit are sent as earlier ones complete. The cap
// keeps a stage from queueing thousands of reads per worker, which costs kernel time.
constexpr size_t kDefaultMinDepth = uring_settings::kDefaultDepth,
                 kDefaultMaxDepth = uring_settings::kDefaultMaxDepth;

// Most reads one stage (slot) keeps in flight: `need`, at least the configured depth, at most
// the cap.
inline size_t slot_limit(size_t need, size_t worker, const uring_settings& settings) {
    uring_options options;
    options.depth = kDefaultMinDepth;
    options = apply_uring_settings(options, settings);
    const size_t cap = std::clamp<size_t>(settings.max_depth.value_or(kDefaultMaxDepth), 1, 4096);
    return std::min(cap, std::max(options.depth, need));
}

// The worker's ring, with room for several stages in flight at once (4 x the per-stage cap, at
// most 4096). Built once, and rebuilt larger only when it has no reads in flight.
inline ring_set& ring_for(worker_fetch& worker, const uring_settings& settings) {
    uring_options options;
    options.depth = kDefaultMinDepth;
    options.batch = 64;
    options.bytes = size_t(1) << 30;
    options = apply_uring_settings(options, settings);
    const size_t cap = std::clamp<size_t>(settings.max_depth.value_or(kDefaultMaxDepth), 1, 4096);
    const size_t depth = std::min<size_t>(4096, std::max(options.depth, 4 * cap));
    if (!worker.ring || (worker.ring->options().depth < depth && !worker.ring->outstanding())) {
        options.depth = depth;
        options.batch = std::min(options.batch, depth);
        worker.ring = std::make_unique<ring_set>(options);
    }
    return *worker.ring;
}

// The next completion of `slot`: a stashed one, else one from the ring (completions of other
// slots that arrive meanwhile are stashed).
inline uring_reader::completion wait_slot(worker_fetch& worker, fetch_slot slot) {
    auto& mine = worker.stash[size_t(slot)];
    if (!mine.empty()) {
        auto completion = std::move(mine.back());
        mine.pop_back();
        return completion;
    }
    if (!worker.in_flight[size_t(slot)])
        throw std::logic_error("fetch: waiting for a slot with no reads in flight");
    for (;;) {
        auto completion = worker.ring->wait();
        const auto completed_slot = slot_of(completion.tag);
        --worker.in_flight[size_t(completed_slot)];
        if (completed_slot == slot)
            return completion;
        worker.stash[size_t(completed_slot)].push_back(std::move(completion));
    }
}

// Takes one completion of any slot off the ring into its slot's stash, which makes room in the
// ring.
inline void receive_any(worker_fetch& worker) {
    auto completion = worker.ring->wait();
    const auto completed_slot = slot_of(completion.tag);
    --worker.in_flight[size_t(completed_slot)];
    worker.stash[size_t(completed_slot)].push_back(std::move(completion));
}

// Waits out `slot`'s reads (error path; other slots' completions are kept).
inline void drain_slot(worker_fetch& worker, fetch_slot slot) {
    while (worker.outstanding(slot))
        wait_slot(worker, slot);
}

// IOPOLL budget: most reads a worker keeps at the device across its rings
// (uring_settings::poll_budget, default 48); 0 = no budget (IOPOLL off).
inline size_t poll_budget(const uring_settings& settings) {
    const bool iopoll = settings.flags && (parse_uring_flags(*settings.flags) & kUringIopoll);
    return iopoll ? std::max<size_t>(1, settings.poll_budget.value_or(48)) : 0;
}

inline bool over_budget(const worker_fetch& worker, size_t budget) {
    return budget && worker.ring && worker.ring->in_device() >= budget;
}

// Whether `slot` can queue another read of `bytes`: room in the ring, under the slot's limit and
// under the IOPOLL budget.
inline bool can_queue(
    const worker_fetch& worker, fetch_slot slot, size_t bytes, size_t limit, size_t budget) {
    return worker.ring->can_submit(bytes) && worker.in_flight[size_t(slot)] < limit &&
           !over_budget(worker, budget);
}

// Queues one read into `slot`'s arena or the worker's window. With the fixed_file and
// fixed_buffers ring flags, the descriptor and the buffer are registered with the ring (once, and
// again when the buffer grows), which saves the per-read file lookup and page pinning in the
// submitting thread.
inline void enqueue_read(worker_fetch& worker,
                         fetch_slot slot,
                         int fd,
                         uint8_t* dest,
                         const fetch_extent& extent,
                         size_t read_index) {
    auto& ring = worker.ring->for_fd(fd);
    ring.register_file(fd);
    // The buffer the read lands in: the worker's window (windowed inline reads) or the slot's
    // arena. Each fetch slot has its own registered-buffer index and the window has one more;
    // they share the worker's ring table. The window must be offered as itself, since a read
    // into it does not lie in the slot's arena and would otherwise go unregistered.
    const bool windowed = worker.window.data && dest >= worker.window.data.get() &&
                          dest < worker.window.data.get() + worker.window.capacity;
    const auto& arena = windowed ? worker.window : worker.arenas[size_t(slot)];
    const fixed_buffer buffer{
        windowed ? uint32_t(kSlotCount) : uint32_t(slot), arena.data.get(), arena.capacity};
    ring.enqueue(fd,
                 dest,
                 extent.bytes,
                 extent.start,
                 tag_of(slot, read_index),
                 std::shared_ptr<void>(arena.data, dest),
                 &buffer);
    ++worker.in_flight[size_t(slot)];
}

// Queues read `extent` of `file` as one read per stripe unit it covers (one for an unstriped file),
// all tagged read_index and written contiguously from `dest`. Returns how many completions the read posts.
inline size_t enqueue_pieces(worker_fetch& worker,
                             fetch_slot slot,
                             const striped_file& file,
                             uint8_t* dest,
                             const fetch_extent& extent,
                             size_t read_index) {
    size_t pieces = 0;
    file.for_each_piece(
        extent.start, extent.bytes, [&](int fd, uint64_t at, size_t bytes, size_t into) {
            enqueue_read(worker, slot, fd, dest + into, fetch_extent{at, bytes, 0}, read_index);
            ++pieces;
        });
    return pieces;
}

// Grows an arena to at least `need` bytes, geometrically (at least doubling, in 2 MiB steps). With
// registered buffers (kUringFixedBuffers) every new arena is registered again, which pins and
// faults in all its pages, so growing to each larger need exactly would re-register often.
inline uint8_t* grow(worker_fetch::arena& arena, size_t need) {
    if (need > arena.capacity) {
        constexpr size_t step = size_t(2) << 20;
        const size_t capacity = (std::max(need, 2 * arena.capacity) + step - 1) / step * step;
        void* p = nullptr;
        if (posix_memalign(&p, kPageBytes, capacity))
            throw std::bad_alloc();
        arena.data =
            std::shared_ptr<uint8_t>(static_cast<uint8_t*>(p), [](uint8_t* q) { std::free(q); });
        arena.capacity = capacity;
    }
    return arena.data.get();
}

inline uint8_t* arena_for(worker_fetch& worker, fetch_slot slot, size_t need) {
    return grow(worker.arenas[size_t(slot)], need);
}

inline uint8_t* window_for(worker_fetch& worker, size_t need) {
    return grow(worker.window, need);
}

inline void check(const uring_reader::completion& done) {
    if (done.result < 0)
        throw std::system_error(-done.result, std::generic_category(), "io_uring fetch read");
    if (size_t(done.result) != done.bytes)
        throw std::runtime_error("io_uring fetch short read");
}

// What one stage reads: the extents' reads (merged when coalescing) and, per read, the items it
// covers. Empty items have no read. Every non-empty extent must be 512-byte aligned.
struct read_plan {
    std::vector<fetch_extent> items, reads;
    std::vector<size_t> order, first, empty;

    read_plan(std::vector<fetch_extent> extents, const fetch_config& config)
        : items(std::move(extents)) {
        for (const auto& extent : items)
            if (extent.bytes &&
                (extent.start % 512 || extent.bytes % 512 || extent.skip >= extent.bytes))
                throw std::invalid_argument("fetch extent must be 512-byte aligned");
        for (size_t i = 0; i < items.size(); ++i)
            if (!items[i].bytes)
                empty.push_back(i);
        if (config.coalesce) {
            auto merged = coalesce_extents(items, config.coalesce_gap);
            reads = std::move(merged.reads);
            order = std::move(merged.order);
            first = std::move(merged.first);
        } else {
            for (size_t i = 0; i < items.size(); ++i)
                if (items[i].bytes) {
                    first.push_back(reads.size());
                    order.push_back(i);
                    reads.push_back(items[i]);
                }
            first.push_back(reads.size());
        }
    }

    // Consumes the items of read g, whose data is at `data`. The read's cache lines, up to
    // kPrefetchBytes, are requested first, all at once: the data has just arrived from the drive
    // and is not in this core's caches, and the consumers' kernels (refinement, reranking) would
    // otherwise wait on it a line or a tile row at a time.
    static constexpr size_t kPrefetchBytes = 16384;

    void deliver(size_t g,
                 const uint8_t* data,
                 size_t worker,
                 const fetch_consumer& consume,
                 std::vector<const uint8_t*>& records) const {
        if (first[g] < first[g + 1]) {
            const size_t i = order[first[g]],
                         from = size_t(items[i].start - reads[g].start) + items[i].skip;
            const size_t to = std::min(reads[g].bytes, from + kPrefetchBytes);
            for (size_t b = from & ~size_t(63); b < to;
                 b += 64)  // one request per 64-byte line; T0: into all levels
                _mm_prefetch(reinterpret_cast<const char*>(data + b), _MM_HINT_T0);
        }
        for (size_t k = first[g]; k < first[g + 1]; ++k) {
            const size_t i = order[k];
            const uint8_t* record = data + (items[i].start - reads[g].start) + items[i].skip;
            records[i] = record;
            consume(i, record, worker);
        }
    }

    // Owner worker of each read for `workers` workers: the least loaded so far, counting the
    // items (records to consume) a read carries, so merged reads do not pile several records'
    // compute on one worker.
    std::vector<size_t> owner;
    size_t owners_for = 0;

    void balance(size_t workers) {
        owner.assign(reads.size(), 0);
        owners_for = workers;
        std::vector<size_t> load(workers, 0);
        for (size_t g = 0; g < reads.size(); ++g) {
            const size_t worker = size_t(std::min_element(load.begin(), load.end()) - load.begin());
            owner[g] = worker;
            load[worker] += first[g + 1] - first[g];
        }
    }

    // Worker w's reads (by balance(), or every stride-th read if the plan was balanced for
    // another team size), their arena offsets, and their total bytes.
    size_t assign(size_t worker,
                  size_t stride,
                  std::vector<size_t>& mine,
                  std::vector<size_t>& at) const {
        mine.clear();
        at.clear();
        size_t need = 0;
        for (size_t g = 0; g < reads.size(); ++g) {
            if (owners_for == stride ? owner[g] != worker : g % stride != worker)
                continue;
            mine.push_back(g);
            at.push_back(need);
            need += reads[g].bytes;
        }
        return need;
    }

    void summarize(fetch_timing* timing) const {
        if (!timing)
            return;
        timing->reads = reads.size();
        timing->bytes = 0;
        for (const auto& r : reads)
            timing->bytes += r.bytes;
    }
};

// One worker's reads in a stage: indices into the plan's reads, their arena offsets, the arena.
struct worker_reads {
    std::vector<size_t> mine, at;
    uint8_t* base = nullptr;
};

}  // namespace mars::io::fetch_detail
