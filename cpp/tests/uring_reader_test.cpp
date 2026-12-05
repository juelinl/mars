// io::uring_reader (io/uring_reader.hpp) on a 1 MiB temporary file of known contents: invalid
// limits and flag combinations are rejected; every flag set, depth and batch size reads the right
// pages within the request and byte bounds. Also shared SQPOLL threads, registered-buffer
// fallbacks, completion polling, a ring driven from another thread, oversized and failing reads,
// and a destructor that drains queued reads.
#include "io/uring_reader.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
#include "core/print.hpp"
using namespace mars::io;

namespace mars::test {

void check(bool x, const char* message) {
    if (!x)
        throw std::runtime_error(message);
}

}  // namespace mars::test

namespace {
// Page-aligned read buffers recycled through a free list, so the registered-buffer slots (ids)
// stay few; `live` counts the buffers handed out and not yet returned.
struct test_buffer {
    unsigned char* data = nullptr;
    size_t capacity = 0;
    uint32_t id = 0;
};

struct test_pool {
    std::vector<test_buffer*> free, all;
    size_t live = 0;
    ~test_pool() {
        for (auto* b : all) {
            std::free(b->data);
            delete b;
        }
    }
    std::shared_ptr<test_buffer> acquire(size_t bytes) {
        test_buffer* b = nullptr;
        for (size_t i = 0; i < free.size(); ++i)
            if (free[i]->capacity >= bytes) {
                b = free[i];
                free.erase(free.begin() + long(i));
                break;
            }
        if (!b) {
            b = new test_buffer{static_cast<unsigned char*>(std::aligned_alloc(4096, bytes)),
                                bytes,
                                uint32_t(all.size())};
            all.push_back(b);
        }
        ++live;
        return std::shared_ptr<test_buffer>(b, [this](test_buffer* x) {
            free.push_back(x);
            --live;
        });
    }
};
}  // namespace

int main() {
    using namespace mars::test;
    char path[] = "/tmp/mars-uring-XXXXXX";
    int fd = mkstemp(path);
    check(fd >= 0, "temporary file");
    unlink(path);
    std::vector<unsigned char> data(256 * 4096);
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = (i / 4096 * 17 + i) % 251;
    check(write(fd, data.data(), data.size()) == ssize_t(data.size()), "fixture write");
    // Invalid limits: zero depth, zero bytes, and a batch larger than the depth.
    for (auto options :
         {uring_options{0, 4096, 1}, uring_options{4, 0, 1}, uring_options{4, 4096, 5}}) {
        bool rejected = false;
        try {
            uring_reader invalid(options);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "invalid limits rejected");
    }
    check(parse_uring_flags("none") == 0, "parse none");
    check(parse_uring_flags("single_issuer,defer_taskrun,fixed_file") ==
              (kUringSingleIssuer | kUringDeferTaskrun | kUringFixedFile),
          "parse flags");
    check(parse_uring_flags(format_uring_flags(kUringSqpoll | kUringFixedFile)) ==
              (kUringSqpoll | kUringFixedFile),
          "format round trip");
    {
        bool rejected = false;
        try {
            parse_uring_flags("bogus");
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "unknown flag rejected");
        rejected = false;
        try {
            uring_reader r(uring_options{4, 4096, 1, kUringDeferTaskrun});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "defer_taskrun without single_issuer rejected");
    }
    test_pool pool;
    {
        bool rejected = false;
        uring_options spin{4, 4096, 1, kUringSingleIssuer | kUringDeferTaskrun};
        spin.spin_us = 10;
        try {
            uring_reader r(spin);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        check(rejected, "spin with deferred task work rejected");
    }
    const unsigned flag_sets[] = {
        0u,
        kUringSingleIssuer | kUringDeferTaskrun | kUringFixedFile,
        kUringCoopTaskrun | kUringFixedFile,
        kUringSqpoll | kUringFixedFile,
        kUringSingleIssuer | kUringDeferTaskrun | kUringFixedFile | kUringFixedBuffers,
        kUringSqpoll | kUringFixedFile | kUringFixedBuffers,
        kUringFixedBuffers};
    // Every flag set, depth and batch size: 100 reads of scattered pages, each completed once with
    // the page's contents, at most `depth` requests and 3 pages in flight.
    for (unsigned flags : flag_sets)
        for (size_t depth : {1, 4, 32})
            for (size_t batch : {1, 4}) {
                if (batch > depth)
                    continue;
                uring_reader reader({depth, 3 * 4096, batch, flags});
                check(reader.register_file(fd) == bool(flags & kUringFixedFile),
                      "file registration follows the flag");
                size_t next = 0, finished = 0;
                std::vector<bool> seen(100);
                while (finished < 100) {
                    while (next < 100 && reader.can_submit(4096)) {
                        std::shared_ptr<test_buffer> b = pool.acquire(4096);
                        const fixed_buffer fixed{b->id, b->data, b->capacity};
                        reader.enqueue(
                            fd, b->data, 4096, (next * 13 % 256) * 4096, next, b, &fixed);
                        ++next;
                    }
                    auto c = reader.wait();
                    check(c.result == 4096, "read size");
                    check(!seen.at(c.tag), "unique completion");
                    seen[c.tag] = true;
                    auto b = std::static_pointer_cast<test_buffer>(c.owner);
                    check(!memcmp(b->data, data.data() + (c.tag * 13 % 256) * 4096, 4096),
                          "read contents");
                    ++finished;
                }
                if (flags & kUringFixedBuffers)
                    check(reader.stats().fixed_reads == 100 && reader.stats().fixed_fallbacks == 0,
                          "registered reads used");
                else
                    check(reader.stats().fixed_reads == 0, "no registered reads without the flag");
                check(reader.stats().peak_requests <= depth, "request bound");
                check(reader.stats().peak_bytes <= 3 * 4096, "byte bound");
            }
    check(pool.live == 0, "owners released");
    {
        // Shared SQPOLL threads: readers in one group attach to one kernel
        // thread (IORING_SETUP_ATTACH_WQ); reads interleaved across readers.
        const size_t threads_before = uring_reader::shared_sq_threads();
        const size_t rings_before = uring_reader::shared_sq_rings();
        std::vector<std::unique_ptr<uring_reader>> readers;
        for (int i = 0; i < 5; ++i) {
            uring_options o{32, 32 * 4096, 4, kUringSqpoll | kUringFixedFile};
            o.sq_group = i % 2;
            readers.push_back(std::make_unique<uring_reader>(o));
            readers.back()->register_file(fd);
        }
        check(uring_reader::shared_sq_threads() == std::max<size_t>(threads_before, 2),
              "two shared threads");
        check(uring_reader::shared_sq_rings() == rings_before + 5, "five attached rings");
        for (size_t round = 0; round < 20; ++round)
            for (size_t i = 0; i < readers.size(); ++i) {
                const size_t tag = round * readers.size() + i, page = tag * 7 % 256;
                std::shared_ptr<test_buffer> b = pool.acquire(4096);
                readers[i]->enqueue(fd, b->data, 4096, page * 4096, tag, b);
                readers[i]->flush();
            }
        for (auto& reader : readers)
            while (reader->outstanding()) {
                auto c = reader->wait();
                auto b = std::static_pointer_cast<test_buffer>(c.owner);
                check(c.result == 4096 &&
                          !memcmp(b->data, data.data() + (c.tag * 7 % 256) * 4096, 4096),
                      "shared SQPOLL read contents");
            }
    }
    {
        // Registered-buffer fallbacks: a slot past the table and a range outside
        // the registered memory both read correctly through ordinary reads.
        uring_reader reader({4, 1 << 20, 1, kUringFixedBuffers});
        std::shared_ptr<test_buffer> b = pool.acquire(8192);
        const fixed_buffer past{1u << 20, b->data, b->capacity};
        reader.enqueue(fd, b->data, 4096, 4096, 0, b, &past);
        check(reader.wait().result == 4096 && !memcmp(b->data, data.data() + 4096, 4096),
              "slot past table falls back");
        const fixed_buffer small{b->id, b->data, 4096};
        reader.enqueue(fd, b->data, 8192, 0, 1, b, &small);
        check(reader.wait().result == 8192 && !memcmp(b->data, data.data(), 8192),
              "range outside registration falls back");
        const fixed_buffer good{b->id, b->data, b->capacity};
        reader.enqueue(fd, b->data, 8192, 8192, 2, b, &good);
        check(reader.wait().result == 8192 && !memcmp(b->data, data.data() + 8192, 8192),
              "registered read contents");
        check(reader.stats().fixed_fallbacks == 2 && reader.stats().fixed_reads == 1 &&
                  reader.stats().fixed_registrations == 1,
              "fallback and registration counters");
    }
    {
        // Userspace completion polling without deferred task work.
        uring_options spin{8, 1 << 20, 2};
        spin.spin_us = 200;
        uring_reader reader(spin);
        for (size_t i = 0; i < 32; ++i) {
            std::shared_ptr<test_buffer> b = pool.acquire(4096);
            reader.enqueue(fd, b->data, 4096, (i % 256) * 4096, i, b);
            auto c = reader.wait();
            check(c.result == 4096, "spin read");
        }
    }
    {
        // A single-issuer ring built on this thread is driven by another one,
        // as the IVF prefetcher does.
        uring_reader reader(
            {8, 1 << 20, 2, kUringSingleIssuer | kUringDeferTaskrun | kUringFixedFile});
        reader.register_file(fd);
        std::thread driver([&] {
            for (size_t i = 0; i < 64; ++i) {
                std::shared_ptr<test_buffer> b = pool.acquire(4096);
                reader.enqueue(fd, b->data, 4096, (i % 256) * 4096, i, b);
                auto c = reader.wait();
                check(c.result == 4096, "cross-thread read");
                auto got = std::static_pointer_cast<test_buffer>(c.owner);
                check(!memcmp(got->data, data.data() + (c.tag % 256) * 4096, 4096),
                      "cross-thread contents");
            }
        });
        driver.join();
    }
    {
        // A request larger than the byte limit runs alone; a bad descriptor and a read past the end
        // complete with an error and a short read; a read still queued at destruction is drained.
        uring_reader reader({4, 4096, 4});
        std::shared_ptr<test_buffer> b = pool.acquire(8192);
        reader.enqueue(fd, b->data, 8192, 0, 0, b);
        check(!reader.can_submit(4096), "oversized request alone");
        check(reader.wait().result == 8192, "oversized read");
        check(reader.stats().oversized == 1, "oversized counter");
        reader.enqueue(-1, b->data, 4096, 0, 1, b);
        check(reader.wait().result < 0, "bad fd error");
        reader.enqueue(fd, b->data, 4096, data.size(), 2, b);
        check(reader.wait().result == 0, "EOF short read");
        reader.enqueue(fd, b->data, 4096, 0, 3, b);
        b.reset();  // destructor must submit and drain safely
    }
    check(pool.live == 0, "destructor drained ownership");
    close(fd);
    mars::print_line("io_uring tests passed");
}
