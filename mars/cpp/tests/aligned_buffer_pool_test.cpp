// io/aligned_buffer_pool.hpp against exact expectations: capacity_for rounds a request up to a
// power of two of at least 4 KiB and throws length_error on overflow; buffers are 4 KiB aligned; a
// released buffer is reused by the next request of its size; eight threads acquiring and releasing
// leave the counters consistent; and a handle stays valid after its pool is destroyed.
#include "io/aligned_buffer_pool.hpp"
#include <future>
#include <limits>
#include <stdexcept>
#include <vector>
using namespace mars::io;

namespace mars::test {

void check(bool b) {
    if (!b)
        throw std::runtime_error("aligned pool test failed");
}

}  // namespace mars::test

int main() {
    using namespace mars::test;
    for (size_t n = 4096; n <= 512 * 1024; n *= 2) {
        check(aligned_buffer_pool::capacity_for(n) == n);
        if (n > 4096)
            check(aligned_buffer_pool::capacity_for(n / 2 + 1) == n);
    }
    check(aligned_buffer_pool::capacity_for(512 * 1024 + 1) == 1024 * 1024);
    check(aligned_buffer_pool::capacity_for(1024 * 1024 + 1) == 2 * 1024 * 1024);
    bool failed = false;
    try {
        aligned_buffer_pool::capacity_for(std::numeric_limits<size_t>::max());
    } catch (const std::length_error&) {
        failed = true;
    }
    check(failed);
    aligned_buffer_handle survivor;
    {
        aligned_buffer_pool pool;
        survivor = pool.acquire(1);
        check(reinterpret_cast<uintptr_t>(survivor->data) % 4096 == 0);
        survivor->data[0] = 71;
        {
            auto large = pool.acquire(700 * 1024);
            check(large->capacity == 1024 * 1024);
            auto larger = pool.acquire(1100 * 1024);
            check(larger->capacity == 2 * 1024 * 1024);
        }
        auto a = pool.acquire(4096);
        check(a->data != survivor->data);
        auto address = a->data;
        a.reset();
        a = pool.acquire(4096);
        check(a->data == address);
        std::vector<std::future<void>> jobs;
        for (size_t t = 0; t < 8; ++t)
            jobs.push_back(std::async(std::launch::async, [&] {
                for (size_t i = 0; i < 100; ++i) {
                    auto b = pool.acquire(4000 + (i % 9) * 8192);
                    b->data[0] = 1;
                }
            }));
        for (auto& j : jobs)
            j.get();
        a.reset();
        check(pool.stats().in_use_bytes == 4096);
        check(pool.stats().reuses > 0);
    }
    check(survivor->data[0] == 71);
    survivor.reset();
}
