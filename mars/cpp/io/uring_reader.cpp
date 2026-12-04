#include "io/uring_reader.hpp"
#include <fcntl.h>
#include <liburing.h>
#include <linux/fiemap.h>
#include <linux/fs.h>
#include <linux/nvme_ioctl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "config/settings.hpp"
#ifndef NVME_URING_CMD_IO
// Kernel headers older than 5.19 lack the passthrough command; its layout is a stable ABI, so it
// is defined here.
struct nvme_uring_cmd {
    __u8 opcode, flags;
    __u16 rsvd1;
    __u32 nsid, cdw2, cdw3;
    __u64 metadata, addr;
    __u32 metadata_len, data_len;
    __u32 cdw10, cdw11, cdw12, cdw13, cdw14, cdw15;
    __u32 timeout_ms, rsvd2;
};

#define NVME_URING_CMD_IO _IOWR('N', 0x80, struct nvme_uring_cmd)
#endif
namespace mars::io {
namespace {
// Process-wide totals over every reader (process_totals()); relaxed atomics.
struct totals_t {
    std::atomic<size_t> submitted{0}, passthrough_reads{0}, passthrough_fallbacks{0},
        peak_requests{0}, rings{0}, deepest_ring{0}, fixed_reads{0}, fixed_fallbacks{0},
        fixed_registrations{0};
};

totals_t& totals() {
    static totals_t t;
    return t;
}

// Time this thread spent in wait() with no completion ready (blocked in the kernel or spinning).
thread_local double t_blocked_ms = 0;

struct blocked_timer {
    std::chrono::steady_clock::time_point from = std::chrono::steady_clock::now();

    ~blocked_timer() {
        t_blocked_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from)
                .count();
    }
};

// Raises `peak` to at least `v` (a lock-free running maximum).
void raise(std::atomic<size_t>& peak, size_t v) {
    size_t cur = peak.load(std::memory_order_relaxed);
    while (v > cur && !peak.compare_exchange_weak(cur, v, std::memory_order_relaxed)) {
    }
}

struct flag_name {
    unsigned bit;
    const char* name;
};

constexpr flag_name kFlagNames[] = {
    {uring_single_issuer, "single_issuer"},
    {uring_defer_taskrun, "defer_taskrun"},
    {uring_coop_taskrun, "coop_taskrun"},
    {uring_sqpoll, "sqpoll"},
    {uring_fixed_file, "fixed_file"},
    {uring_fixed_buffers, "fixed_buffers"},
    {uring_iopoll, "iopoll"},
    {uring_passthrough, "passthrough"},
};
}  // namespace

unsigned parse_uring_flags(const std::string& text) {
    unsigned flags = 0;
    std::stringstream in(text);
    std::string part;
    while (std::getline(in, part, ',')) {
        if (part.empty() || part == "none")
            continue;
        bool found = false;
        for (const auto& f : kFlagNames)
            if (part == f.name) {
                flags |= f.bit;
                found = true;
            }
        if (!found)
            throw std::invalid_argument("unknown io_uring flag: " + part);
    }
    return flags;
}

std::string format_uring_flags(unsigned flags) {
    std::string out;
    for (const auto& f : kFlagNames)
        if (flags & f.bit)
            out += (out.empty() ? "" : ",") + std::string(f.name);
    return out.empty() ? "none" : out;
}

uring_options apply_uring_settings(uring_options o, const uring_settings& u) {
    if (u.depth) {
        o.depth = *u.depth;
        o.batch = std::min(o.batch, o.depth);  // a ring submits at most its depth at once
    }
    if (u.flags)
        o.flags = parse_uring_flags(*u.flags);
    if (o.flags & uring_sqpoll)
        o.sq_group = 0;  // every SQPOLL ring shares one kernel thread
    return o;
}

namespace {
// Shared SQPOLL threads: one small anchor ring per group owns the kernel thread, and readers
// attach to it. Anchors live as long as the process, so a group's thread survives its readers
// and is reused by later ones.
struct sq_anchors {
    std::mutex mutex;
    std::vector<std::unique_ptr<io_uring>> rings;
    size_t attached = 0;

    ~sq_anchors() {
        for (auto& r : rings)
            if (r)
                io_uring_queue_exit(r.get());
    }
};

sq_anchors& anchors() {
    static sq_anchors a;
    return a;
}

int sq_anchor_fd(size_t group, int cpu, unsigned idle_ms) {
    auto& a = anchors();
    std::lock_guard<std::mutex> lock(a.mutex);
    if (a.rings.size() <= group)
        a.rings.resize(group + 1);
    if (!a.rings[group]) {
        auto ring = std::make_unique<io_uring>();
        io_uring_params p{};
        p.flags = IORING_SETUP_SQPOLL;
        p.sq_thread_idle = idle_ms;
        if (cpu >= 0) {
            p.flags |= IORING_SETUP_SQ_AFF;
            p.sq_thread_cpu = unsigned(cpu);
        }
        const int rc = io_uring_queue_init_params(2, ring.get(), &p);
        if (rc < 0)
            throw std::system_error(-rc, std::generic_category(), "io_uring SQPOLL anchor");
        a.rings[group] = std::move(ring);
    }
    ++a.attached;
    return a.rings[group]->ring_fd;
}
}  // namespace

size_t uring_reader::shared_sq_threads() {
    auto& a = anchors();
    std::lock_guard<std::mutex> lock(a.mutex);
    return size_t(
        std::count_if(a.rings.begin(), a.rings.end(), [](const auto& r) { return bool(r); }));
}

size_t uring_reader::shared_sq_rings() {
    auto& a = anchors();
    std::lock_guard<std::mutex> lock(a.mutex);
    return a.attached;
}

namespace {
// Where an O_DIRECT file's bytes live on its NVMe namespace, for passthrough reads.
struct nvme_target {
    int ng = -1;  // /dev/ngXnY
    uint32_t nsid = 0;
    unsigned lba_shift = 9;  // log2 logical block size
    uint64_t max_bytes = 0;  // largest transfer (max_hw_sectors_kb)

    struct extent {
        uint64_t logical, physical, length;  // bytes; physical from the namespace start
    };

    std::vector<extent> extents;  // sorted by logical

    ~nvme_target() {
        if (ng >= 0)
            close(ng);
    }

    // The namespace byte offset of [offset, offset + n) in `physical`, or false when the range
    // is not inside one extent.
    bool map(uint64_t offset, size_t n, uint64_t& physical) const {
        auto it = std::upper_bound(
            extents.begin(), extents.end(), offset, [](uint64_t o, const extent& e) {
                return o < e.logical;
            });
        if (it == extents.begin())
            return false;
        --it;
        if (offset + n > it->logical + it->length)
            return false;
        physical = it->physical + (offset - it->logical);
        return true;
    }
};

std::string read_line(const std::string& path) {
    std::ifstream in(path);
    std::string s;
    std::getline(in, s);
    return s;
}

std::unique_ptr<nvme_target> open_nvme_target(int fd) {
    struct stat st {};

    if (fstat(fd, &st))
        throw std::system_error(errno, std::generic_category(), "passthrough: fstat");
    const std::string dev = "/sys/dev/block/" + std::to_string(major(st.st_dev)) + ":" +
                            std::to_string(minor(st.st_dev));
    char link[512] = {};
    if (readlink(dev.c_str(), link, sizeof(link) - 1) < 0)
        throw std::runtime_error("passthrough: no block device for the file (" + dev + ")");
    std::string name =
        std::string(link).substr(std::string(link).rfind('/') + 1);  // nvme1n1 or nvme1n1p2
    uint64_t partition_start = 0;
    const std::string start = read_line(dev + "/start");
    if (!start.empty()) {  // a partition: its start in 512-byte sectors, parent namespace name
        partition_start = std::stoull(start) * 512;
        name = name.substr(0, name.rfind('p'));
    }
    if (name.rfind("nvme", 0) != 0)
        throw std::runtime_error("passthrough: " + name + " is not an NVMe namespace");
    auto t = std::make_unique<nvme_target>();
    const std::string ng = "/dev/ng" + name.substr(4);
    // Without CAP_SYS_ADMIN the kernel accepts I/O commands only on a device opened for writing
    // (or commands the drive's effects log marks read-only), so open read-write when permitted.
    // Only reads are ever issued.
    t->ng = open(ng.c_str(), O_RDWR);
    if (t->ng < 0)
        t->ng = open(ng.c_str(), O_RDONLY);
    if (t->ng < 0)
        throw std::system_error(errno, std::generic_category(), "passthrough: open " + ng);
    const int nsid = ioctl(t->ng, NVME_IOCTL_ID);
    if (nsid <= 0)
        throw std::system_error(errno, std::generic_category(), "passthrough: NVME_IOCTL_ID");
    t->nsid = uint32_t(nsid);
    const unsigned block =
        unsigned(std::stoul(read_line("/sys/block/" + name + "/queue/logical_block_size")));
    t->lba_shift = unsigned(__builtin_ctz(block));
    t->max_bytes = std::stoull(read_line("/sys/block/" + name + "/queue/max_hw_sectors_kb")) * 1024;
    // The file's extents (FIEMAP), in batches.
    constexpr unsigned batch = 256;
    std::vector<uint8_t> buf(sizeof(fiemap) + batch * sizeof(fiemap_extent));
    uint64_t next = 0;
    for (bool last = false; !last;) {
        auto* fm = reinterpret_cast<fiemap*>(buf.data());
        std::memset(fm, 0, buf.size());
        fm->fm_start = next;
        fm->fm_length = ~uint64_t(0) - next;
        fm->fm_flags = FIEMAP_FLAG_SYNC;
        fm->fm_extent_count = batch;
        if (ioctl(fd, FS_IOC_FIEMAP, fm))
            throw std::system_error(errno, std::generic_category(), "passthrough: FIEMAP");
        if (!fm->fm_mapped_extents)
            break;
        for (unsigned i = 0; i < fm->fm_mapped_extents; ++i) {
            const auto& e = fm->fm_extents[i];
            // Only plain allocated data can be read at its physical address.
            if (!(e.fe_flags & (FIEMAP_EXTENT_UNKNOWN | FIEMAP_EXTENT_DELALLOC |
                                FIEMAP_EXTENT_ENCODED | FIEMAP_EXTENT_NOT_ALIGNED |
                                FIEMAP_EXTENT_DATA_INLINE | FIEMAP_EXTENT_UNWRITTEN)))
                t->extents.push_back({e.fe_logical, partition_start + e.fe_physical, e.fe_length});
            next = e.fe_logical + e.fe_length;
            last = last || (e.fe_flags & FIEMAP_EXTENT_LAST);
        }
    }
    return t;
}

// The process's target for `fd`'s file (by device and inode), shared by every ring: the FIEMAP
// walk and the /dev/ngXnY open run once per file, not once per ring, so they do not add to the
// first queries' latency.
std::shared_ptr<const nvme_target> shared_nvme_target(int fd) {
    struct stat st {};

    if (fstat(fd, &st))
        throw std::system_error(errno, std::generic_category(), "passthrough: fstat");
    static std::mutex mutex;
    static std::map<std::pair<dev_t, ino_t>, std::shared_ptr<const nvme_target>> cache;
    std::lock_guard<std::mutex> lock(mutex);
    auto& t = cache[{st.st_dev, st.st_ino}];
    if (!t)
        t = open_nvme_target(fd);
    return t;
}
}  // namespace

struct uring_reader::impl {
    // Requests live in a fixed slot table indexed by the SQE user data, so the hot path neither
    // allocates nor hashes.
    struct slot {
        completion done;
        std::chrono::steady_clock::time_point start;
    };

    static constexpr unsigned kFileSlots = 8;
    static constexpr unsigned kBufferSlots = 4096;
    io_uring ring{};
    uring_options options;
    counters count;
    size_t bytes = 0, unsubmitted = 0;
    // A single-issuer ring belongs to the task that enables it. It is created disabled and
    // enabled on first use, so a reader may be constructed on one thread and driven by another
    // (as the IVF partition loader does).
    bool enabled = true;
    std::vector<slot> slots;
    std::vector<uint32_t> free_slots;
    std::vector<int> files;  // registered descriptors by slot, -1 when empty
    // Registered buffer table: base address per slot (nullptr = empty), and slots the kernel
    // refused, which stay on ordinary reads.
    std::vector<void*> buffers;
    std::vector<bool> refused;
    // Passthrough: the namespace target of each file read so far, and which slots carry NVMe
    // commands.
    std::map<int, std::shared_ptr<const nvme_target>> targets;
    std::vector<bool> nvme_slot;

    explicit impl(uring_options o) : options(o) {
        if (!o.depth || o.depth > 4096 || !o.bytes || !o.batch || o.batch > o.depth)
            throw std::invalid_argument("invalid io_uring limits");
        if ((o.flags & uring_defer_taskrun) && !(o.flags & uring_single_issuer))
            throw std::invalid_argument("defer_taskrun requires single_issuer");
        if ((o.flags & uring_sqpoll) && (o.flags & uring_defer_taskrun))
            throw std::invalid_argument("sqpoll cannot be combined with defer_taskrun");
        // Deferred or cooperative task work posts completions only when the owner enters the
        // kernel, so a user-space poll would never observe them.
        if (o.spin_us && (o.flags & (uring_defer_taskrun | uring_coop_taskrun)))
            throw std::invalid_argument(
                "spin_us requires completions posted without "
                "entering the kernel (no defer/coop_taskrun)");
        io_uring_params p{};
        if (o.flags & uring_single_issuer) {
            p.flags |= IORING_SETUP_SINGLE_ISSUER | IORING_SETUP_R_DISABLED;
            enabled = false;
        }
        if (o.flags & uring_defer_taskrun)
            p.flags |= IORING_SETUP_DEFER_TASKRUN;
        if (o.flags & uring_coop_taskrun)
            p.flags |= IORING_SETUP_COOP_TASKRUN;
        if (o.flags & uring_iopoll)
            p.flags |= IORING_SETUP_IOPOLL;
        if (o.flags & uring_passthrough)
            p.flags |= IORING_SETUP_SQE128 | IORING_SETUP_CQE32;
        if (o.spin_us && (o.flags & uring_iopoll) && !(o.flags & uring_sqpoll))
            throw std::invalid_argument(
                "spin_us with iopoll needs sqpoll (polled completions are reaped in the kernel)");
        if (o.flags & uring_sqpoll) {
            p.flags |= IORING_SETUP_SQPOLL;
            p.sq_thread_idle = o.sq_idle_ms;
            if (o.sq_group >= 0) {
                // Join the shared thread; its CPU is the anchor's.
                p.flags |= IORING_SETUP_ATTACH_WQ;
                p.wq_fd = unsigned(sq_anchor_fd(size_t(o.sq_group), o.sq_cpu, o.sq_idle_ms));
            } else if (o.sq_cpu >= 0) {
                p.flags |= IORING_SETUP_SQ_AFF;
                p.sq_thread_cpu = unsigned(o.sq_cpu);
            }
        }
        // The SQPOLL thread may post a completion before it publishes that it has consumed the
        // submission entry, so the submission queue gets slack beyond the admission depth;
        // otherwise a just-freed request could find it momentarily full.
        const unsigned entries = unsigned(o.flags & uring_sqpoll ? 2 * o.depth : o.depth);
        int rc = io_uring_queue_init_params(entries, &ring, &p);
        if (rc < 0)
            throw std::system_error(
                -rc,
                std::generic_category(),
                "io_uring_queue_init (flags " + format_uring_flags(o.flags) + ")");
        totals().rings.fetch_add(1, std::memory_order_relaxed);
        raise(totals().deepest_ring, o.depth);
        slots.resize(o.depth);
        nvme_slot.assign(o.depth, false);
        free_slots.reserve(o.depth);
        for (size_t i = o.depth; i-- > 0;)
            free_slots.push_back(uint32_t(i));
        if (o.flags & uring_fixed_file) {
            files.assign(kFileSlots, -1);
            rc = io_uring_register_files(&ring, files.data(), kFileSlots);
            if (rc < 0) {
                io_uring_queue_exit(&ring);
                throw std::system_error(-rc, std::generic_category(), "io_uring_register_files");
            }
        }
        if (o.flags & uring_fixed_buffers) {
            // A sparse table; buffers are registered lazily from the owner thread.
            rc = io_uring_register_buffers_sparse(&ring, kBufferSlots);
            if (rc < 0) {
                io_uring_queue_exit(&ring);
                throw std::system_error(
                    -rc, std::generic_category(), "io_uring_register_buffers_sparse");
            }
            buffers.assign(kBufferSlots, nullptr);
            refused.assign(kBufferSlots, false);
        }
    }

    size_t pending() const { return options.depth - free_slots.size(); }

    // Returns the registered slot covering [buffer, buffer + n), or -1.
    int fixed_slot(const fixed_buffer* f, const void* buffer, size_t n) {
        if (buffers.empty() || !f || f->slot >= kBufferSlots || !f->base)
            return -1;
        auto* base = static_cast<unsigned char*>(f->base);
        auto* p = static_cast<const unsigned char*>(buffer);
        if (p < base || p + n > base + f->capacity)
            return -1;
        if (buffers[f->slot] != f->base) {
            if (refused[f->slot])
                return -1;
            iovec iov{f->base, f->capacity};
            int rc = io_uring_register_buffers_update_tag(&ring, f->slot, &iov, nullptr, 1);
            if (rc < 0) {
                // Typically ENOMEM under RLIMIT_MEMLOCK: this buffer stays unregistered.
                refused[f->slot] = true;
                return -1;
            }
            buffers[f->slot] = f->base;
            ++count.fixed_registrations;
            totals().fixed_registrations.fetch_add(1, std::memory_order_relaxed);
        }
        return int(f->slot);
    }

    void enable() {
        if (enabled)
            return;
        int rc = io_uring_enable_rings(&ring);
        if (rc < 0)
            throw std::system_error(-rc, std::generic_category(), "io_uring_enable_rings");
        enabled = true;
    }

    int file_slot(int fd) const {
        for (size_t i = 0; i < files.size(); ++i)
            if (files[i] == fd)
                return int(i);
        return -1;
    }

    void flush() {
        // Count our own unsubmitted entries: with SQPOLL the kernel consumes the ring
        // asynchronously, so io_uring_sq_ready() does not tell what is left to submit.
        while (unsubmitted) {
            int rc = io_uring_submit(&ring);
            ++count.submit_calls;
            if (rc == -EINTR)
                continue;
            if (rc < 0)
                throw std::system_error(-rc, std::generic_category(), "io_uring_submit");
            if (!rc && !(options.flags & uring_sqpoll))
                throw std::runtime_error("io_uring submission made no progress");
            // The kernel stops at an entry that fails to start (it completes with the error); the
            // entries after it are still to submit.
            unsubmitted -= std::min<size_t>(unsubmitted, size_t(rc));
            if (options.flags & uring_sqpoll)
                unsubmitted = 0;
        }
    }

    completion wait() {
        if (!pending())
            throw std::logic_error("no outstanding reads");
        io_uring_cqe* cqe = nullptr;
        if (io_uring_peek_cqe(&ring, &cqe) == 0 && cqe)
            return consume(cqe);
        const blocked_timer blocked;  // nothing ready: the rest of this call is waiting
        int rc;
        if (options.spin_us) {
            // Completions are posted without our entering the kernel under SQPOLL, and by task
            // work on return to user space otherwise, so a short user-space poll can avoid
            // sleeping. Submit first so that the reads exist.
            flush();
            const auto until =
                std::chrono::steady_clock::now() + std::chrono::microseconds(options.spin_us);
            do {
                if (io_uring_peek_cqe(&ring, &cqe) == 0 && cqe) {
                    ++count.spin_hits;
                    return consume(cqe);
                }
            } while (std::chrono::steady_clock::now() < until);
        }
        ++count.wait_calls;
        if (unsubmitted && !(options.flags & uring_sqpoll)) {
            // One system call submits the pending batch and waits for a completion.
            do {
                rc = io_uring_submit_and_wait(&ring, 1);
            } while (rc == -EINTR);
            ++count.submit_calls;
            if (rc < 0)
                throw std::system_error(-rc, std::generic_category(), "io_uring_submit_and_wait");
            unsubmitted -= std::min<size_t>(unsubmitted, size_t(rc));
            if (unsubmitted) {
                // Stopped at a failed entry, whose completion is posted: submit the rest.
                flush();
                if (io_uring_peek_cqe(&ring, &cqe) == 0 && cqe)
                    return consume(cqe);
            }
        } else {
            flush();
        }
        do {
            rc = io_uring_wait_cqe(&ring, &cqe);
        } while (rc == -EINTR);
        if (rc < 0)
            throw std::system_error(-rc, std::generic_category(), "io_uring_wait_cqe");
        return consume(cqe);
    }

    completion consume(io_uring_cqe* cqe) {
        const auto index = io_uring_cqe_get_data64(cqe);
        if (index >= slots.size())
            std::terminate();
        auto& s = slots[index];
        auto result = std::move(s.done);
        // An NVMe command completes with status 0 (success), a positive NVMe status or a negative
        // errno; success is reported as the bytes read, an NVMe status as -EIO.
        result.result = nvme_slot[index] ? (cqe->res == 0  ? int(result.bytes)
                                            : cqe->res > 0 ? -EIO
                                                           : cqe->res)
                                         : cqe->res;
        if (options.timing)
            result.elapsed_ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - s.start)
                                    .count();
        io_uring_cqe_seen(&ring, cqe);
        bytes -= result.bytes;
        free_slots.push_back(uint32_t(index));
        ++count.completed;
        return result;
    }

    ~impl() {
        // Never release destinations while the kernel can still write to them.
        // A fatal ring failure during draining cannot be recovered safely here.
        try {
            while (pending())
                wait();
        } catch (...) {
            std::terminate();
        }
        io_uring_queue_exit(&ring);
    }
};

uring_reader::uring_reader(uring_options o) : state_(std::make_unique<impl>(o)) {}

bool uring_reader::register_file(int fd) {
    auto& s = *state_;
    if (!(s.options.flags & uring_fixed_file) || fd < 0)
        return false;
    if (s.file_slot(fd) >= 0)
        return true;
    const int free = s.file_slot(-1);
    if (free < 0)
        return false;
    int rc = io_uring_register_files_update(&s.ring, unsigned(free), &fd, 1);
    if (rc < 0)
        throw std::system_error(-rc, std::generic_category(), "io_uring_register_files_update");
    s.files[size_t(free)] = fd;
    return true;
}

bool uring_reader::can_submit(size_t n) const {
    auto& s = *state_;
    const size_t pending = s.pending();
    return n && n <= INT_MAX && pending < s.options.depth &&
           (!pending || (n <= s.options.bytes && s.bytes <= s.options.bytes - n));
}

void uring_reader::enqueue(int fd,
                           void* buffer,
                           size_t n,
                           uint64_t offset,
                           size_t tag,
                           std::shared_ptr<void> owner,
                           const fixed_buffer* fixed) {
    auto& s = *state_;
    if (!buffer || !owner || !can_submit(n))
        throw std::invalid_argument("read admission or destination invalid");
    s.enable();
    auto* sqe = io_uring_get_sqe(&s.ring);
    if (!sqe) {
        // With SQPOLL the kernel may not have consumed earlier entries yet.
        s.flush();
        if (s.options.flags & uring_sqpoll) {
            int rc = io_uring_sqring_wait(&s.ring);
            if (rc < 0)
                throw std::system_error(-rc, std::generic_category(), "io_uring_sqring_wait");
        }
        sqe = io_uring_get_sqe(&s.ring);
        if (!sqe)
            throw std::logic_error("submission ring unexpectedly full");
    }
    const uint32_t index = s.free_slots.back();
    s.free_slots.pop_back();
    auto& slot = s.slots[index];
    slot.done = {tag, n, 0, 0, std::move(owner)};
    if (s.options.timing)
        slot.start = std::chrono::steady_clock::now();
    s.nvme_slot[index] = false;
    if (s.options.flags & uring_passthrough) {
        auto found = s.targets.find(fd);
        if (found == s.targets.end())
            found = s.targets.emplace(fd, shared_nvme_target(fd)).first;
        const auto& t = *found->second;
        uint64_t physical = 0;
        const uint64_t mask = (uint64_t(1) << t.lba_shift) - 1;
        if (n <= t.max_bytes && !(offset & mask) && !(n & mask) && t.map(offset, n, physical)) {
            // A reused entry keeps an earlier read's fields (fixed-file flag, buffer index), which
            // the command would inherit: clear all 128 bytes.
            std::memset(sqe, 0, 2 * sizeof(*sqe));
            sqe->opcode = IORING_OP_URING_CMD;
            sqe->fd = t.ng;
            sqe->cmd_op = NVME_URING_CMD_IO;
            auto* cmd = reinterpret_cast<nvme_uring_cmd*>(sqe->cmd);
            std::memset(cmd, 0, sizeof(*cmd));
            const uint64_t lba = physical >> t.lba_shift;
            cmd->opcode = 0x02;  // NVMe read
            cmd->nsid = t.nsid;
            cmd->addr = uint64_t(reinterpret_cast<uintptr_t>(buffer));
            cmd->data_len = uint32_t(n);
            cmd->cdw10 = uint32_t(lba);
            cmd->cdw11 = uint32_t(lba >> 32);
            cmd->cdw12 = uint32_t((n >> t.lba_shift) - 1);  // number of blocks, 0-based
            s.nvme_slot[index] = true;
            ++s.count.passthrough_reads;
            totals().passthrough_reads.fetch_add(1, std::memory_order_relaxed);
            io_uring_sqe_set_data64(sqe, index);
            s.bytes += n;
            ++s.unsubmitted;
            ++s.count.submitted;
            totals().submitted.fetch_add(1, std::memory_order_relaxed);
            s.count.peak_requests = std::max(s.count.peak_requests, s.pending());
            raise(totals().peak_requests, s.pending());
            s.count.peak_bytes = std::max(s.count.peak_bytes, s.bytes);
            if (s.unsubmitted >= s.options.batch)
                s.flush();
            return;
        }
        ++s.count.passthrough_fallbacks;
        totals().passthrough_fallbacks.fetch_add(1, std::memory_order_relaxed);
    }
    const int registered = s.files.empty() ? -1 : s.file_slot(fd);
    const int buffer_slot = s.buffers.empty() ? -1 : s.fixed_slot(fixed, buffer, n);
    if (buffer_slot >= 0) {
        io_uring_prep_read_fixed(
            sqe, registered >= 0 ? registered : fd, buffer, unsigned(n), offset, buffer_slot);
        ++s.count.fixed_reads;
        totals().fixed_reads.fetch_add(1, std::memory_order_relaxed);
    } else {
        io_uring_prep_read(sqe, registered >= 0 ? registered : fd, buffer, unsigned(n), offset);
        if (!s.buffers.empty()) {
            ++s.count.fixed_fallbacks;
            totals().fixed_fallbacks.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (registered >= 0)
        sqe->flags |= IOSQE_FIXED_FILE;
    io_uring_sqe_set_data64(sqe, index);
    s.bytes += n;
    ++s.unsubmitted;
    ++s.count.submitted;
    totals().submitted.fetch_add(1, std::memory_order_relaxed);
    if (n > s.options.bytes)
        ++s.count.oversized;
    s.count.peak_requests = std::max(s.count.peak_requests, s.pending());
    raise(totals().peak_requests, s.pending());
    s.count.peak_bytes = std::max(s.count.peak_bytes, s.bytes);
    if (s.unsubmitted >= s.options.batch)
        s.flush();
}

void uring_reader::flush() {
    state_->flush();
}

uring_reader::completion uring_reader::wait() {
    return state_->wait();
}

bool uring_reader::try_pop(completion& out) {
    if ((state_->options.flags & uring_iopoll) && !(state_->options.flags & uring_sqpoll))
        throw std::logic_error("try_pop cannot reap polled completions without sqpoll");
    io_uring_cqe* cqe = nullptr;
    int rc = io_uring_peek_cqe(&state_->ring, &cqe);
    if (rc == -EAGAIN)
        return false;
    if (rc < 0)
        throw std::system_error(-rc, std::generic_category(), "io_uring_peek_cqe");
    out = state_->consume(cqe);
    return true;
}

size_t uring_reader::outstanding() const {
    return state_->pending();
}

size_t uring_reader::in_device() const {
    const size_t posted = io_uring_cq_ready(&state_->ring);
    return state_->pending() - std::min(state_->pending(), posted);
}

void uring_reader::poll() {
    auto& s = *state_;
    if (!(s.options.flags & uring_iopoll) || !s.pending())
        return;
    s.flush();
    int rc;
    do {
        rc = io_uring_get_events(&s.ring);
    } while (rc == -EINTR);
    if (rc < 0 && rc != -EAGAIN && rc != -EBUSY)
        throw std::system_error(-rc, std::generic_category(), "io_uring_get_events");
}

uring_reader::counters uring_reader::stats() const {
    return state_->count;
}

void uring_reader::reset_stats() {
    if (outstanding())
        throw std::logic_error("reader not drained");
    state_->count = {};
}

const uring_options& uring_reader::options() const {
    return state_->options;
}

uring_reader::~uring_reader() = default;

double uring_reader::thread_blocked_ms() {
    return t_blocked_ms;
}

uring_reader::process_counters uring_reader::process_totals() {
    auto& t = totals();
    auto get = [](const std::atomic<size_t>& a) {
        return a.load(std::memory_order_relaxed);
    };
    return {get(t.submitted),
            get(t.passthrough_reads),
            get(t.passthrough_fallbacks),
            get(t.peak_requests),
            get(t.rings),
            get(t.deepest_ring),
            get(t.fixed_reads),
            get(t.fixed_fallbacks),
            get(t.fixed_registrations)};
}
}  // namespace mars::io
