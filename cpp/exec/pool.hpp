#pragma once
// exec::pool: persistent worker threads shared by every team built on it (the arena model of
// oneTBB, reduced to flat fork-join jobs).
//
// A team call posts one job of `slots` slots; a slot is the team's worker index. The calling
// thread runs only its own job's slots, so other queries' work never lengthens its wait. Pool
// workers claim slots of the job with the lowest priority value first; with the query's
// admission order as the priority, the oldest query in flight gets workers first. Idle workers
// spin for `spin_us`, then sleep.
//
// Jobs have no barriers, so a slot never waits for another: a job completes even if only its
// caller runs it.
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace mars::exec {
class pool {
public:
    struct options {
        size_t workers = 0;     // pool threads (callers run slots too)
        std::vector<int> cpus;  // pin worker i to cpus[i % size]; empty = no pinning
        // Idle spin before a worker sleeps. Much shorter spins let workers fall asleep between
        // one query's calls and add wake-up latency to each call.
        size_t spin_us = 500;
    };

    explicit pool(const options&);
    ~pool();
    pool(const pool&) = delete;
    pool& operator=(const pool&) = delete;

    size_t size() const { return threads_.size(); }

    static constexpr size_t kMaxSlots = 255;  // per job

    // Runs invoke(context, slot) for every slot in [0, slots) on the caller and any free workers;
    // returns when all slots are done. At most kMaxSlots slots.
    void run(size_t slots, uint64_t priority, void (*invoke)(void*, size_t), void* context);

    // Totals since construction: jobs posted, slots run, slots the callers ran, worker sleeps.
    struct counters {
        uint64_t jobs = 0, slots = 0, caller_slots = 0, sleeps = 0;
    };

    counters stats() const;

private:
    // A pool-owned job record, reused and never freed, so a worker holding a stale pointer never
    // touches freed memory. Slots are claimed without the mutex by compare-and-swap on `state`,
    // which packs a sequence number, the slot count and the next slot (see pool.cpp).
    struct job {
        void (*invoke)(void*, size_t) = nullptr;
        void* context = nullptr;
        size_t slots = 0;
        uint64_t priority = 0;
        std::atomic<uint64_t> state{0};
        std::atomic<uint32_t> done{0};  // slots finished; the caller waits on it (atomic wait)
    };

    static bool take(job& j, size_t& slot);  // claims the next slot of j, if any
    // A slot of the best open job, for a worker.
    bool claim_any(job*& picked, size_t& slot);
    void update_best();   // under mutex_
    void finish(job& j);  // counts a finished slot and wakes the caller after the last one
    void worker(size_t index);

    mutable std::mutex mutex_;
    std::condition_variable wake_;
    size_t sleepers_ = 0;  // workers asleep on wake_ (under mutex_); a post notifies only if any
    std::vector<std::unique_ptr<job>> records_;  // under mutex_
    std::vector<job*> free_;                     // under mutex_
    std::vector<job*> open_;                     // posted jobs not yet retired (under mutex_)
    std::atomic<job*> best_{nullptr};            // highest-priority open job with free slots
    std::atomic<uint64_t> generation_{0};  // bumped on every post, which spinning workers watch
    bool stop_ = false;
    size_t spin_us_;
    std::vector<std::thread> threads_;
    std::atomic<uint64_t> jobs_{0}, slots_{0}, caller_slots_{0}, sleeps_{0};
};
}  // namespace mars::exec
