// fetch_batch, one stage read in the pread, inline or stream mode (io/fetch.hpp), and the
// helpers that plan reads: alignment, coalescing and the mode's configuration.
#include "io/fetch.hpp"
#include "io/fetch_worker.hpp"

namespace mars::io {
using namespace fetch_detail;

namespace {}  // namespace

fetch_config fetch_config_from(const settings& s) {
    const auto& disk = s.disk;
    const std::string& name = disk.fetch_backend;
    const fetch_mode mode = name == "pread"    ? fetch_mode::pread
                            : name == "stream" ? fetch_mode::stream
                            : name == "cross"  ? fetch_mode::cross
                                               : fetch_mode::inline_ring;
    fetch_config c;
    c.mode = mode;
    c.coalesce = disk.coalesce_reads;
    c.coalesce_gap = disk.coalesce_gap_bytes;
    c.align = disk.direct_align;
    c.chunk = disk.fetch_chunk;
    c.ahead = disk.fetch_ahead;
    c.uring = s.uring;
    return c;
}

const char* fetch_mode_name(fetch_mode mode) {
    switch (mode) {
        case fetch_mode::pread:
            return "pread";
        case fetch_mode::inline_ring:
            return "inline";
        case fetch_mode::stream:
            return "stream";
        case fetch_mode::cross:
            return "cross";
    }
    return "?";
}

size_t direct_align(int fd, size_t requested) {
    if (requested)
        return requested;
#ifdef STATX_DIOALIGN
    struct statx sx {};

    if (fd >= 0 && statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 &&
        (sx.stx_mask & STATX_DIOALIGN)) {
        const size_t a = sx.stx_dio_offset_align;
        if (a >= 512 && a <= page_bytes && !(a & (a - 1)))
            return a;
    }
#endif
    // Fallback (headers or kernels without STATX_DIOALIGN): the logical block size of the file
    // system's block device from sysfs (for a partition, its disk's).
    struct stat st {};

    if (fd >= 0 && fstat(fd, &st) == 0) {
        const std::string dev = "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" +
                                std::to_string(minor(st.st_dev));
        for (const char* rel : {"/queue/logical_block_size", "/../queue/logical_block_size"}) {
            std::ifstream in(dev + rel);
            size_t a = 0;
            if (in >> a && a >= 512 && a <= page_bytes && !(a & (a - 1)))
                return a;
        }
    }
    return page_bytes;
}

fetch_extent aligned_extent(uint64_t offset, size_t bytes, size_t align) {
    fetch_extent e;
    if (!bytes)
        return e;
    e.start = offset / align * align;
    e.skip = size_t(offset - e.start);
    e.bytes = (e.skip + bytes + align - 1) / align * align;
    return e;
}

coalesced_reads coalesce_extents(const std::vector<fetch_extent>& extents, size_t gap_bytes) {
    if (gap_bytes % 512)
        throw std::invalid_argument("coalescing gap must be a multiple of 512");
    coalesced_reads out;
    for (size_t i = 0; i < extents.size(); ++i)
        if (extents[i].bytes)
            out.order.push_back(i);
    std::sort(out.order.begin(), out.order.end(), [&](size_t a, size_t b) {
        return extents[a].start < extents[b].start;
    });
    for (size_t k = 0; k < out.order.size(); ++k) {
        const auto& e = extents[out.order[k]];
        if (!out.reads.empty() &&
            e.start <= out.reads.back().start + out.reads.back().bytes + gap_bytes) {
            auto& r = out.reads.back();
            r.bytes = size_t(std::max(r.start + r.bytes, e.start + e.bytes) - r.start);
        } else {
            out.reads.push_back({e.start, e.bytes, 0});
            out.first.push_back(k);
        }
    }
    out.first.push_back(out.order.size());
    return out;
}

void fetch_batch(const exec::team& team,
                 const striped_file& file,
                 const std::vector<fetch_extent>& extents,
                 fetch_slot slot,
                 const fetch_config& config,
                 bool overlap,
                 const fetch_consumer& consume,
                 fetch_timing* timing,
                 std::vector<const uint8_t*>* records_out) {
    auto mode = config.mode;
    if (mode == fetch_mode::cross)
        mode = fetch_mode::stream;
    read_plan plan(extents, config);
    plan.balance(team.size());
    std::vector<const uint8_t*> records(plan.items.size(), nullptr);
    const auto started = clock::now();
    std::vector<double> fetched(team.size(), 0), computed(team.size(), 0);
    const size_t chunk = std::max<size_t>(1, config.chunk), ahead = config.ahead;
    std::vector<double> blocked(team.size(), 0);
    team.run([&](exec::region& r) {
        const size_t tid = r.worker(), stride = r.size();
        const double blocked_from = uring_reader::thread_blocked_ms();
        auto& scratch = r.local<worker_fetch>();
        worker_reads w;
        const size_t need = plan.assign(tid, stride, w.mine, w.at);
        ring_set* ring = nullptr;
        std::exception_ptr error;
        // Windowed inline reads (fetch_config::window_bytes): reads take space in submission
        // order from a ring buffer of `window` bytes. Consuming a read frees it, and its space
        // is reused once every earlier read is freed too.
        const bool windowed =
            mode == fetch_mode::inline_ring && overlap && !records_out && config.window_bytes;
        size_t window = need;
        if (windowed) {
            size_t largest = 0;
            for (size_t g : w.mine)
                largest = std::max(largest, plan.reads[g].bytes);
            window = std::min(need, std::max(config.window_bytes, largest));
        }
        std::vector<char> freed;  // windowed: read j consumed
        size_t oldest = 0, head = 0,
               queued = 0;            // first read not freed, next free byte, reads given space
        auto place = [&](size_t j) {  // space for read j at w.at[j]; false: wait for earlier reads
            const size_t b = plan.reads[w.mine[j]].bytes;
            size_t at;
            if (oldest == queued)
                at = 0;
            else if (const size_t tail = w.at[oldest]; tail < head)
                at = head + b <= window ? head : (b <= tail ? 0 : window);
            else
                at = head + b <= tail ? head : window;
            if (at == window)
                return false;
            w.at[j] = at;
            head = at + b;
            ++queued;
            return true;
        };
        auto release = [&](size_t j) {
            freed[j] = 1;
            while (oldest < queued && freed[oldest])
                ++oldest;
        };
        try {
            if (!w.mine.empty())
                w.base = windowed ? window_for(scratch, window) : arena_for(scratch, slot, window);
            if (windowed)
                freed.assign(w.mine.size(), 0);
            auto dest = [&](size_t j) {
                return w.base + w.at[j];
            };
            auto deliver = [&](size_t j) {
                const auto t = clock::now();
                plan.deliver(w.mine[j], dest(j), tid, consume, records);
                computed[tid] += ms_since(t);
            };
            // Queues read j as its pieces (one per stripe unit); returns its completion count.
            auto enqueue = [&](size_t j) {
                return enqueue_pieces(scratch, slot, file, dest(j), plan.reads[w.mine[j]], j);
            };
            if (mode == fetch_mode::pread) {
                for (size_t j = 0; j < w.mine.size(); ++j) {
                    read_pieces(file, dest(j), plan.reads[w.mine[j]]);
                    deliver(j);
                }
            } else if (mode == fetch_mode::inline_ring) {
                // Up to the slot's limit in flight; each read is consumed as it completes
                // (overlap) or after the worker's last read.
                if (!w.mine.empty())
                    ring = &ring_for(scratch, config.uring);
                const size_t limit = slot_limit(0, tid, config.uring),
                             budget = poll_budget(config.uring);
                std::vector<size_t> done,
                    remaining(w.mine.size(), 0);  // pieces of read j still in flight
                auto finish = [&](const uring_reader::completion& c) {
                    check(c);
                    const size_t j = index_of(c.tag);
                    if (--remaining[j])
                        return;
                    if (overlap) {
                        deliver(j);
                        if (windowed)
                            release(j);
                    } else {
                        done.push_back(j);
                    }
                };
                for (size_t j = 0; j < w.mine.size(); ++j) {
                    while (!can_queue(scratch, slot, plan.reads[w.mine[j]].bytes, limit, budget) ||
                           (windowed && !place(j))) {
                        if (scratch.outstanding(slot))
                            finish(wait_slot(scratch, slot));
                        else  // the ring or the IOPOLL budget is held by other slots' reads
                            receive_any(scratch);
                    }
                    remaining[j] = enqueue(j);
                }
                while (ring && scratch.outstanding(slot))
                    finish(wait_slot(scratch, slot));
                fetched[tid] = ms_since(started);
                for (size_t j : done)
                    deliver(j);
            } else {
                // stream: chunks c + 1 .. c + ahead are in flight while chunk c is consumed;
                // a chunk is submitted with one system call.
                const size_t chunks = (w.mine.size() + chunk - 1) / chunk;
                if (chunks)
                    ring = &ring_for(scratch, config.uring);
                const size_t limit = slot_limit((ahead + 1) * chunk, tid, config.uring),
                             budget = poll_budget(config.uring);
                std::vector<size_t> left(chunks, 0);
                size_t next = 0;
                auto take = [&] {  // one of this slot's completions
                    const auto done = wait_slot(scratch, slot);
                    check(done);
                    --left[index_of(done.tag) / chunk];
                };
                auto submit = [&](size_t c) {
                    for (size_t j = c * chunk; j < std::min(w.mine.size(), (c + 1) * chunk); ++j) {
                        while (
                            !can_queue(scratch, slot, plan.reads[w.mine[j]].bytes, limit, budget)) {
                            if (scratch.outstanding(slot))
                                take();
                            else
                                receive_any(scratch);
                        }
                        left[c] += enqueue(j);
                    }
                    ring->flush();
                };
                for (; next < std::min(chunks, ahead + 1); ++next)
                    submit(next);
                for (size_t c = 0; c < chunks; ++c) {
                    while (left[c])
                        take();
                    if (next < chunks)
                        submit(next++);
                    for (size_t j = c * chunk; j < std::min(w.mine.size(), (c + 1) * chunk); ++j)
                        deliver(j);
                }
                fetched[tid] = ms_since(started);
            }
        } catch (...) {
            error = std::current_exception();
            try {
                if (ring)
                    drain_slot(scratch, slot);
            } catch (...) {
            }
        }
        blocked[tid] = uring_reader::thread_blocked_ms() - blocked_from;
        if (!error)
            try {
                for (size_t k = tid; k < plan.empty.size(); k += stride)
                    consume(plan.empty[k], nullptr, tid);
            } catch (...) {
                error = std::current_exception();
            }
        if (error)
            r.fail(error);
    });
    if (timing) {
        plan.summarize(timing);
        timing->span_ms = ms_since(started);
        timing->fetch_ms = *std::max_element(fetched.begin(), fetched.end());
        timing->compute_ms = *std::max_element(computed.begin(), computed.end());
        timing->blocked_ms = std::accumulate(blocked.begin(), blocked.end(), 0.0);
    }
    if (records_out)
        *records_out = std::move(records);
}

}  // namespace mars::io
