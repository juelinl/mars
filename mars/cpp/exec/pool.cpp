#include "exec/pool.hpp"
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace mars::exec {
namespace {
// job::state packs the record's sequence number (bits 40-63, changed on every reuse), the job's
// slot count (bits 32-39) and its next unclaimed slot (bits 0-31). The sequence number keeps a
// compare-and-swap from a stale worker from succeeding on a reused record.
constexpr uint64_t pack(uint64_t seq, uint64_t slots, uint64_t next) {
    return seq << 40 | slots << 32 | next;
}

constexpr size_t slots_of(uint64_t s) {
    return size_t(s >> 32 & 0xff);
}

constexpr size_t next_of(uint64_t s) {
    return size_t(s & 0xffffffff);
}

// Spin loops read the clock once per kClockEvery pauses: reading it on every pause costs a
// noticeable share of the cycles.
constexpr unsigned kClockEvery = 64;
}  // namespace

pool::pool(const options& o) : spin_us_(o.spin_us) {
    threads_.reserve(o.workers);
    for (size_t i = 0; i < o.workers; ++i) {
        threads_.emplace_back([this, i] { worker(i); });
        if (!o.cpus.empty()) {
            cpu_set_t one;
            CPU_ZERO(&one);
            CPU_SET(o.cpus[i % o.cpus.size()], &one);
            pthread_setaffinity_np(threads_.back().native_handle(), sizeof(one), &one);
        }
    }
}

pool::~pool() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
        generation_.fetch_add(1, std::memory_order_release);
    }
    wake_.notify_all();
    for (auto& t : threads_)
        t.join();
}

bool pool::take(job& j, size_t& slot) {
    uint64_t s = j.state.load(std::memory_order_acquire);
    while (next_of(s) < slots_of(s))
        if (j.state.compare_exchange_weak(
                s, s + 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
            slot = next_of(s);
            return true;
        }
    return false;
}

void pool::update_best() {
    job* best = nullptr;
    for (job* j : open_) {
        const uint64_t s = j->state.load(std::memory_order_acquire);
        if (next_of(s) < slots_of(s) && (!best || j->priority < best->priority))
            best = j;
    }
    best_.store(best, std::memory_order_release);
}

void pool::finish(job& j) {
    // Read slots before the increment: once done reaches slots the caller may reuse the record.
    // The notify after it is still safe, since records are never freed and a waiter on a reused
    // record re-checks its count. It costs no system call when nobody waits.
    const size_t slots = j.slots;
    if (j.done.fetch_add(1, std::memory_order_acq_rel) + 1 == slots)
        j.done.notify_all();
}

void pool::run(size_t slots, uint64_t priority, void (*invoke)(void*, size_t), void* context) {
    if (!slots)
        return;
    if (slots > 255)
        throw std::invalid_argument("exec::pool supports at most 255 slots per job");
    jobs_.fetch_add(1, std::memory_order_relaxed);
    const bool shared = slots > 1 && !threads_.empty();
    bool wake = false;
    job* j;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (free_.empty()) {
            records_.push_back(std::make_unique<job>());
            free_.push_back(records_.back().get());
        }
        j = free_.back();
        free_.pop_back();
        j->invoke = invoke;
        j->context = context;
        j->priority = priority;
        j->slots = slots;
        j->done.store(0, std::memory_order_relaxed);
        // Publishing the new state with release makes the fields above visible to any thread
        // that claims one of its slots.
        const uint64_t seq = ((j->state.load(std::memory_order_relaxed) >> 40) + 1) & 0xffffff;
        j->state.store(pack(seq, slots, 0), std::memory_order_release);
        if (shared) {
            open_.push_back(j);
            update_best();
            generation_.fetch_add(1, std::memory_order_release);
            // Spinning workers see the new generation; only sleepers need the condition variable.
            wake = sleepers_ > 0;
        }
    }
    if (wake)
        wake_.notify_all();
    size_t slot, mine = 0;
    while (take(*j, slot)) {
        invoke(context, slot);
        ++mine;
        finish(*j);
    }
    // Every slot is claimed: retire the job from the open list.
    if (shared) {
        std::lock_guard<std::mutex> lock(mutex_);
        open_.erase(std::find(open_.begin(), open_.end(), j));
        update_best();
    }
    caller_slots_.fetch_add(mine, std::memory_order_relaxed);
    slots_.fetch_add(slots, std::memory_order_relaxed);
    // Workers still running slots of j: spin briefly, then sleep on the count.
    const auto spin_until = std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
    for (unsigned spins = 1; j->done.load(std::memory_order_acquire) != slots; ++spins) {
        if (spins % kClockEvery || std::chrono::steady_clock::now() < spin_until) {
            _mm_pause();  // the x86 spin-wait hint: a short delay before the next poll
            continue;
        }
        for (uint32_t d; (d = j->done.load(std::memory_order_acquire)) != slots;)
            j->done.wait(d, std::memory_order_acquire);
    }
    {
        std::lock_guard<std::mutex> lock(mutex_);
        free_.push_back(j);
    }
}

bool pool::claim_any(job*& picked, size_t& slot) {
    // Fast path: the best open job, without the mutex. A stale pointer is safe: records are
    // never freed, and a claim succeeds only on a published job with an unclaimed slot, which
    // cannot finish and be reused before that slot does.
    if (job* j = best_.load(std::memory_order_acquire); j && take(*j, slot)) {
        picked = j;
        return true;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    update_best();
    job* j = best_.load(std::memory_order_relaxed);
    if (!j || !take(*j, slot))
        return false;
    picked = j;
    return true;
}

void pool::worker(size_t) {
    uint64_t seen = generation_.load(std::memory_order_acquire);
    for (;;) {
        job* picked;
        size_t slot;
        if (claim_any(picked, slot)) {
            picked->invoke(picked->context, slot);
            finish(*picked);
            continue;
        }
        // Nothing to claim: spin on the generation, then sleep until a post.
        const auto spin_until =
            std::chrono::steady_clock::now() + std::chrono::microseconds(spin_us_);
        bool posted = false;
        for (unsigned spins = 1;
             spins % kClockEvery || std::chrono::steady_clock::now() < spin_until;
             ++spins) {
            const uint64_t now = generation_.load(std::memory_order_acquire);
            if (now != seen) {
                seen = now;
                posted = true;
                break;
            }
            _mm_pause();
        }
        if (posted)
            continue;
        std::unique_lock<std::mutex> lock(mutex_);
        if (stop_)
            return;
        if (open_.empty()) {
            sleeps_.fetch_add(1, std::memory_order_relaxed);
            ++sleepers_;
            wake_.wait(lock, [&] { return stop_ || !open_.empty(); });
            --sleepers_;
            if (stop_)
                return;
        }
        seen = generation_.load(std::memory_order_acquire);
    }
}

pool::counters pool::stats() const {
    return {jobs_.load(), slots_.load(), caller_slots_.load(), sleeps_.load()};
}
}  // namespace mars::exec
