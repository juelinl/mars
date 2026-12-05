// fetch_batch, one stage read on the stage's workers' io_uring rings (io/fetch.hpp), and the
// helpers that plan reads: alignment, coalescing and the configuration.
#include "io/fetch.hpp"
#include "io/fetch_worker.hpp"

namespace mars::io {
using namespace fetch_detail;

namespace {}  // namespace

fetch_config fetch_config_from(const device_settings& settings) {
    const auto& disk = settings.disk;
    fetch_config config;
    config.coalesce = disk.coalesce_reads;
    config.coalesce_gap = disk.coalesce_gap_bytes;
    config.align = disk.direct_align;
    config.uring = settings.uring;
    return config;
}

size_t direct_align(int fd, size_t requested) {
    if (requested)
        return requested;
#ifdef STATX_DIOALIGN
    struct statx sx {};

    if (fd >= 0 && statx(fd, "", AT_EMPTY_PATH, STATX_DIOALIGN, &sx) == 0 &&
        (sx.stx_mask & STATX_DIOALIGN)) {
        const size_t alignment = sx.stx_dio_offset_align;
        if (alignment >= 512 && alignment <= kPageBytes && !(alignment & (alignment - 1)))
            return alignment;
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
            size_t alignment = 0;
            if (in >> alignment && alignment >= 512 && alignment <= kPageBytes &&
                !(alignment & (alignment - 1)))
                return alignment;
        }
    }
    return kPageBytes;
}

fetch_extent aligned_extent(uint64_t offset, size_t bytes, size_t align) {
    fetch_extent extent;
    if (!bytes)
        return extent;
    extent.start = offset / align * align;
    extent.skip = size_t(offset - extent.start);
    extent.bytes = (extent.skip + bytes + align - 1) / align * align;
    return extent;
}

coalesced_reads coalesce_extents(const std::vector<fetch_extent>& extents, size_t gap_bytes) {
    if (gap_bytes % 512)
        throw std::invalid_argument("coalescing gap must be a multiple of 512");
    coalesced_reads out;
    for (size_t i = 0; i < extents.size(); ++i)
        if (extents[i].bytes)
            out.order.push_back(i);
    std::sort(out.order.begin(), out.order.end(), [&](size_t left, size_t right) {
        return extents[left].start < extents[right].start;
    });
    for (size_t k = 0; k < out.order.size(); ++k) {
        const auto& extent = extents[out.order[k]];
        if (!out.reads.empty() &&
            extent.start <= out.reads.back().start + out.reads.back().bytes + gap_bytes) {
            auto& read = out.reads.back();
            read.bytes =
                size_t(std::max(read.start + read.bytes, extent.start + extent.bytes) - read.start);
        } else {
            out.reads.push_back({extent.start, extent.bytes, 0});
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
    read_plan plan(extents, config);
    plan.balance(team.size());
    std::vector<const uint8_t*> records(plan.items.size(), nullptr);
    const auto started = clock::now();
    std::vector<double> fetched(team.size(), 0), computed(team.size(), 0);
    std::vector<double> blocked(team.size(), 0);
    team.run([&](exec::region& region) {
        const size_t tid = region.worker(), stride = region.size();
        const double blocked_from = uring_reader::thread_blocked_ms();
        auto& scratch = region.local<worker_fetch>();
        worker_reads worker;
        const size_t need = plan.assign(tid, stride, worker.mine, worker.at);
        ring_set* ring = nullptr;
        std::exception_ptr error;
        // Windowed reads (fetch_config::window_bytes): reads take space in submission
        // order from a ring buffer of `window` bytes. Consuming a read frees it, and its space
        // is reused once every earlier read is freed too.
        const bool windowed = overlap && !records_out && config.window_bytes;
        size_t window = need;
        if (windowed) {
            size_t largest = 0;
            for (size_t g : worker.mine)
                largest = std::max(largest, plan.reads[g].bytes);
            window = std::min(need, std::max(config.window_bytes, largest));
        }
        std::vector<char> freed;  // windowed: read j consumed
        size_t oldest = 0, head = 0,
               queued = 0;  // first read not freed, next free byte, reads given space
        auto place =
            [&](size_t j) {  // space for read j at worker.at[j]; false: wait for earlier reads
                const size_t read_bytes = plan.reads[worker.mine[j]].bytes;
                size_t at;
                if (oldest == queued)
                    at = 0;
                else if (const size_t tail = worker.at[oldest]; tail < head)
                    at = head + read_bytes <= window ? head : (read_bytes <= tail ? 0 : window);
                else
                    at = head + read_bytes <= tail ? head : window;
                if (at == window)
                    return false;
                worker.at[j] = at;
                head = at + read_bytes;
                ++queued;
                return true;
            };
        auto release = [&](size_t j) {
            freed[j] = 1;
            while (oldest < queued && freed[oldest])
                ++oldest;
        };
        try {
            if (!worker.mine.empty())
                worker.base =
                    windowed ? window_for(scratch, window) : arena_for(scratch, slot, window);
            if (windowed)
                freed.assign(worker.mine.size(), 0);
            auto dest = [&](size_t j) {
                return worker.base + worker.at[j];
            };
            auto deliver = [&](size_t j) {
                const auto t = clock::now();
                plan.deliver(worker.mine[j], dest(j), tid, consume, records);
                computed[tid] += ms_since(t);
            };
            // Queues read j as its pieces (one per stripe unit); returns its completion count.
            auto enqueue = [&](size_t j) {
                return enqueue_pieces(scratch, slot, file, dest(j), plan.reads[worker.mine[j]], j);
            };
            {
                // Up to the slot's limit in flight; each read is consumed as it completes
                // (overlap) or after the worker's last read.
                if (!worker.mine.empty())
                    ring = &ring_for(scratch, config.uring);
                const size_t limit = slot_limit(0, tid, config.uring),
                             budget = poll_budget(config.uring);
                std::vector<size_t> done,
                    remaining(worker.mine.size(), 0);  // pieces of read j still in flight
                auto finish = [&](const uring_reader::completion& config) {
                    check(config);
                    const size_t j = index_of(config.tag);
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
                for (size_t j = 0; j < worker.mine.size(); ++j) {
                    while (!can_queue(
                               scratch, slot, plan.reads[worker.mine[j]].bytes, limit, budget) ||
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
            region.fail(error);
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
