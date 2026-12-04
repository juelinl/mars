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
constexpr size_t page_bytes = 4096, slot_count = 9;
using clock = std::chrono::steady_clock;

inline double ms_since(clock::time_point t) {
    return std::chrono::duration<double, std::milli>(clock::now() - t).count();
}

// A worker's io_uring ring, which serves every read of the worker. (Per-drive rings with shared
// SQPOLL threads, mars_search --drive-rings, were removed in 2026-11.)
class ring_set {
public:
    explicit ring_set(uring_options o) : base_(o), ring_(std::make_unique<uring_reader>(o)) {}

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
    std::array<arena, slot_count> arenas;
    // Windowed inline reads (fetch_config::window_bytes) of every slot. Such a read is consumed
    // before its fetch_batch returns, so stages that read one after another share one window.
    arena window;
    std::array<size_t, slot_count>
        in_flight{};  // reads of the slot submitted, completion not yet received
    std::array<std::vector<uring_reader::completion>, slot_count>
        stash;  // received, not yet consumed

    size_t outstanding(fetch_slot s) const {
        return in_flight[size_t(s)] + stash[size_t(s)].size();
    }
};

// A read's tag: its slot in the high 16 bits, its index within the stage's reads below.
constexpr unsigned tag_slot_shift = 48;

inline size_t tag_of(fetch_slot slot, size_t j) {
    return (size_t(slot) << tag_slot_shift) | j;
}

inline size_t index_of(size_t tag) {
    return tag & ((size_t(1) << tag_slot_shift) - 1);
}

inline fetch_slot slot_of(size_t tag) {
    return fetch_slot(tag >> tag_slot_shift);
}

// Reads in flight per stage (slot): at least uring_settings::depth (default 256) and at most
// max_depth (default 512). Reads beyond the limit are sent as earlier ones complete. The cap
// keeps a stage from queueing thousands of reads per worker, which costs kernel time in the
// cross-query pipeline, where a stage's reads are all submitted at once.
constexpr size_t default_min_depth = uring_settings::default_depth,
                 default_max_depth = uring_settings::default_max_depth;

// Most reads one stage (slot) keeps in flight: `need`, at least the configured depth, at most
// the cap.
inline size_t slot_limit(size_t need, size_t worker, const uring_settings& settings) {
    uring_options o;
    o.depth = default_min_depth;
    o = apply_uring_settings(o, settings);
    const size_t cap = std::clamp<size_t>(settings.max_depth.value_or(default_max_depth), 1, 4096);
    return std::min(cap, std::max(o.depth, need));
}

// The worker's ring, with room for several stages in flight at once (4 x the per-stage cap, at
// most 4096). Built once, and rebuilt larger only when it has no reads in flight.
inline ring_set& ring_for(worker_fetch& w, const uring_settings& settings) {
    uring_options o;
    o.depth = default_min_depth;
    o.batch = 64;
    o.bytes = size_t(1) << 30;
    o = apply_uring_settings(o, settings);
    const size_t cap = std::clamp<size_t>(settings.max_depth.value_or(default_max_depth), 1, 4096);
    const size_t depth = std::min<size_t>(4096, std::max(o.depth, 4 * cap));
    if (!w.ring || (w.ring->options().depth < depth && !w.ring->outstanding())) {
        o.depth = depth;
        o.batch = std::min(o.batch, depth);
        w.ring = std::make_unique<ring_set>(o);
    }
    return *w.ring;
}

// The next completion of `slot`: a stashed one, else one from the ring (completions of other
// slots that arrive meanwhile are stashed).
inline uring_reader::completion wait_slot(worker_fetch& w, fetch_slot slot) {
    auto& mine = w.stash[size_t(slot)];
    if (!mine.empty()) {
        auto c = std::move(mine.back());
        mine.pop_back();
        return c;
    }
    if (!w.in_flight[size_t(slot)])
        throw std::logic_error("fetch: waiting for a slot with no reads in flight");
    for (;;) {
        auto c = w.ring->wait();
        const auto s = slot_of(c.tag);
        --w.in_flight[size_t(s)];
        if (s == slot)
            return c;
        w.stash[size_t(s)].push_back(std::move(c));
    }
}

// Takes one completion of any slot off the ring into its slot's stash, which makes room in the
// ring.
inline void receive_any(worker_fetch& w) {
    auto c = w.ring->wait();
    const auto s = slot_of(c.tag);
    --w.in_flight[size_t(s)];
    w.stash[size_t(s)].push_back(std::move(c));
}

// Waits out `slot`'s reads (error path; other slots' completions are kept).
inline void drain_slot(worker_fetch& w, fetch_slot slot) {
    while (w.outstanding(slot))
        wait_slot(w, slot);
}

// IOPOLL budget: most reads a worker keeps at the device across its rings
// (uring_settings::poll_budget, default 48); 0 = no budget (IOPOLL off).
inline size_t poll_budget(const uring_settings& settings) {
    const bool iopoll = settings.flags && (parse_uring_flags(*settings.flags) & uring_iopoll);
    return iopoll ? std::max<size_t>(1, settings.poll_budget.value_or(48)) : 0;
}

inline bool over_budget(const worker_fetch& w, size_t budget) {
    return budget && w.ring && w.ring->in_device() >= budget;
}

// Whether `slot` can queue another read of `bytes`: room in the ring, under the slot's limit and
// under the IOPOLL budget.
inline bool can_queue(
    const worker_fetch& w, fetch_slot slot, size_t bytes, size_t limit, size_t budget) {
    return w.ring->can_submit(bytes) && w.in_flight[size_t(slot)] < limit &&
           !over_budget(w, budget);
}

// Queues one read into `slot`'s arena or the worker's window. With the fixed_file and
// fixed_buffers ring flags, the descriptor and the buffer are registered with the ring (once, and
// again when the buffer grows), which saves the per-read file lookup and page pinning in the
// submitting thread.
inline void enqueue_read(
    worker_fetch& w, fetch_slot slot, int fd, uint8_t* dest, const fetch_extent& e, size_t j) {
    auto& ring = w.ring->for_fd(fd);
    ring.register_file(fd);
    // The buffer the read lands in: the worker's window (windowed inline reads) or the slot's
    // arena. Each fetch slot has its own registered-buffer index and the window has one more;
    // they share the worker's ring table. The window must be offered as itself, since a read
    // into it does not lie in the slot's arena and would otherwise go unregistered.
    const bool windowed = w.window.data && dest >= w.window.data.get() &&
                          dest < w.window.data.get() + w.window.capacity;
    const auto& a = windowed ? w.window : w.arenas[size_t(slot)];
    const fixed_buffer buffer{
        windowed ? uint32_t(slot_count) : uint32_t(slot), a.data.get(), a.capacity};
    ring.enqueue(
        fd, dest, e.bytes, e.start, tag_of(slot, j), std::shared_ptr<void>(a.data, dest), &buffer);
    ++w.in_flight[size_t(slot)];
}

// Queues read `e` of `file` as one read per stripe unit it covers (one for an unstriped file),
// all tagged j and written contiguously from `dest`. Returns how many completions read j posts.
inline size_t enqueue_pieces(worker_fetch& w,
                             fetch_slot slot,
                             const striped_file& file,
                             uint8_t* dest,
                             const fetch_extent& e,
                             size_t j) {
    size_t n = 0;
    file.for_each_piece(e.start, e.bytes, [&](int fd, uint64_t at, size_t bytes, size_t into) {
        enqueue_read(w, slot, fd, dest + into, fetch_extent{at, bytes, 0}, j);
        ++n;
    });
    return n;
}

// Grows an arena to at least `need` bytes, geometrically (at least doubling, in 2 MiB steps). With
// registered buffers (uring_fixed_buffers) every new arena is registered again, which pins and
// faults in all its pages, so growing to each larger need exactly would re-register often.
inline uint8_t* grow(worker_fetch::arena& a, size_t need) {
    if (need > a.capacity) {
        constexpr size_t step = size_t(2) << 20;
        const size_t capacity = (std::max(need, 2 * a.capacity) + step - 1) / step * step;
        void* p = nullptr;
        if (posix_memalign(&p, page_bytes, capacity))
            throw std::bad_alloc();
        a.data =
            std::shared_ptr<uint8_t>(static_cast<uint8_t*>(p), [](uint8_t* q) { std::free(q); });
        a.capacity = capacity;
    }
    return a.data.get();
}

inline uint8_t* arena_for(worker_fetch& w, fetch_slot slot, size_t need) {
    return grow(w.arenas[size_t(slot)], need);
}

inline uint8_t* window_for(worker_fetch& w, size_t need) {
    return grow(w.window, need);
}

inline void read_at(int fd, uint8_t* data, size_t bytes, uint64_t offset) {
    while (bytes) {
        const auto n = pread(fd, data, bytes, off_t(offset));
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0)
            throw std::system_error(errno, std::generic_category(), "fetch pread");
        if (n == 0)
            throw std::runtime_error("fetch pread: unexpected end of file");
        data += n;
        bytes -= size_t(n);
        offset += uint64_t(n);
    }
}

// Reads `e` of `file` with blocking pread(2), one stripe unit piece at a time.
inline void read_pieces(const striped_file& file, uint8_t* dest, const fetch_extent& e) {
    file.for_each_piece(e.start, e.bytes, [&](int fd, uint64_t at, size_t bytes, size_t into) {
        read_at(fd, dest + into, bytes, at);
    });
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
        for (const auto& e : items)
            if (e.bytes && (e.start % 512 || e.bytes % 512 || e.skip >= e.bytes))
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
    // prefetch_bytes, are requested first, all at once: the data has just arrived from the drive
    // and is not in this core's caches, and the consumers' kernels (refinement, reranking) would
    // otherwise wait on it a line or a tile row at a time.
    static constexpr size_t prefetch_bytes = 16384;

    void deliver(size_t g,
                 const uint8_t* data,
                 size_t worker,
                 const fetch_consumer& consume,
                 std::vector<const uint8_t*>& records) const {
        if (first[g] < first[g + 1]) {
            const size_t i = order[first[g]],
                         from = size_t(items[i].start - reads[g].start) + items[i].skip;
            const size_t to = std::min(reads[g].bytes, from + prefetch_bytes);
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
            const size_t w = size_t(std::min_element(load.begin(), load.end()) - load.begin());
            owner[g] = w;
            load[w] += first[g + 1] - first[g];
        }
    }

    // Worker w's reads (by balance(), or every stride-th read if the plan was balanced for
    // another team size), their arena offsets, and their total bytes.
    size_t assign(size_t w,
                  size_t stride,
                  std::vector<size_t>& mine,
                  std::vector<size_t>& at) const {
        mine.clear();
        at.clear();
        size_t need = 0;
        for (size_t g = 0; g < reads.size(); ++g) {
            if (owners_for == stride ? owner[g] != w : g % stride != w)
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

// Whether `mode` reads through io_uring.
inline bool uring_mode(fetch_mode mode) {
    return mode != fetch_mode::pread;
}
}  // namespace mars::io::fetch_detail
