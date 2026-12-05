// io/fetch.hpp: reads that workers add to a fetch_trickle from inside a running fetch_batch
// (another slot's reads in flight on the same rings), plus a fetch_job submitted before they are
// consumed, must each be delivered once with the file's data. An add beyond a worker's arena is
// refused whole. Exits 77 (skipped) on a system error, such as io_uring being unavailable.
#include <fcntl.h>
#include <fmt/format.h>
#include <unistd.h>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>
#include "core/print.hpp"
#include "exec/team.hpp"
#include "io/fetch.hpp"
using namespace mars::io;
using namespace fmt::literals;

int main() {
    constexpr size_t page = 4096, pages = 96;
    char path[] = "fetch_trickle_test.XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        mars::print_stderr("mkstemp failed");
        return 1;
    }
    unlink(path);
    try {
        std::vector<uint8_t> image(pages * page);
        for (size_t p = 0; p < pages; ++p)
            for (size_t b = 0; b < page; ++b)
                image[p * page + b] = uint8_t(p * 7 + b % 13);
        if (pwrite(fd, image.data(), image.size(), 0) != ssize_t(image.size()))
            throw std::runtime_error("pwrite");
        auto extent = [&](size_t p) {
            return fetch_extent{p * page, page, 0};
        };
        auto same = [&](size_t p, const uint8_t* data) {
            for (size_t b = 0; b < page; ++b)
                if (data[b] != image[p * page + b])
                    return false;
            return true;
        };
        fetch_config config;  // inline ring
        const mars::exec::team team(2);
        const striped_file file(fd);
        for (int round = 0; round < 3; ++round) {  // reused rings and arenas across rounds
            fetch_trickle trickle;
            trickle.begin(team, file, fetch_slot::kResidualAlt, config, 6 * page);
            std::vector<fetch_extent> first;
            for (size_t p = 0; p < 32; ++p)
                first.push_back(extent(p));
            std::atomic<size_t> bad{0}, added{0}, refused{0};
            fetch_batch(team,
                        file,
                        first,
                        fetch_slot::kResidual,
                        config,
                        true,
                        [&](size_t i, const uint8_t* data, size_t worker) {
                            if (!same(i, data))
                                ++bad;
                            // Every fourth page read adds page 32 + i / 4 to the trickle.
                            // Each worker's arena holds six pages, so some of the eight adds
                            // may be refused.
                            if (i % 4)
                                return;
                            if (trickle.add(team, worker, {extent(32 + i / 4)}, {32 + i / 4}))
                                ++added;
                            else
                                ++refused;
                        });
            fetch_job job;  // submitted while the early reads are in flight, consumed after them
            std::vector<fetch_extent> late;
            for (size_t p = 64; p < 80; ++p)
                late.push_back(extent(p));
            job.submit(team, file, late, fetch_slot::kResidual, config);
            std::vector<int> got(pages, 0);
            fetch_timing timing;
            trickle.consume(
                team,
                [&](size_t id, const uint8_t* data, size_t) {
                    if (!data || !same(id, data))
                        ++bad;
                    ++got[id];
                },
                &timing);
            job.consume(team, [&](size_t i, const uint8_t* data, size_t) {
                if (!same(64 + i, data))
                    ++bad;
                ++got[64 + i];
            });
            size_t early = 0;
            for (size_t p = 32; p < 40; ++p)
                early += got[p];
            for (size_t p = 64; p < 80; ++p)
                if (got[p] != 1)
                    throw std::runtime_error("late read not delivered once");
            if (bad)
                throw std::runtime_error("wrong data");
            if (early != added || added + refused != 8)
                throw std::runtime_error("early reads lost or duplicated");
            if (timing.reads != added || timing.bytes != added * page)
                throw std::runtime_error("early read counts");
        }
        // One worker's arena holds six pages: of four two-page adds, the fourth is refused whole.
        const mars::exec::team one(1);
        fetch_trickle trickle;
        trickle.begin(one, file, fetch_slot::kResidualAlt, config, 6 * page);
        size_t accepted = 0;
        one.run([&](mars::exec::region& region) {
            for (size_t p = 0; p < 4; ++p)
                accepted +=
                    trickle.add(one, region.worker(), {extent(p), extent(p + 40)}, {p, p + 40});
        });
        size_t delivered = 0;
        trickle.consume(one, [&](size_t id, const uint8_t* data, size_t) {
            if (!same(id, data))
                throw std::runtime_error("wrong data (one worker)");
            ++delivered;
        });
        if (accepted != 3 || delivered != 6)
            throw std::runtime_error("capacity refusal");
        mars::print_line(
            "PASS early reads during another slot's batch, overlapped late job, capacity refusal");
    } catch (const std::system_error& e) {
        mars::print_stderr("SKIP {error}", "error"_a = e.what());
        close(fd);
        return 77;
    } catch (const std::exception& e) {
        mars::print_stderr("{error}", "error"_a = e.what());
        close(fd);
        return 1;
    }
    close(fd);
}
