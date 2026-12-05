// exec/team.hpp on its own pool and on shared pools (also with no workers, the caller running
// every slot, and shared by concurrent callers), against exact coverage counts: loops visit every
// item once on a valid worker, blocks are contiguous, failures propagate (also region::fail before
// a shared loop), scratch is per worker (local) or per team (shared) and kept across calls, nested
// calls run, and a call on a team wider than a pool job uses at most pool::kMaxSlots workers.
#include <algorithm>
#include <atomic>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>
#include "core/print.hpp"
#include "exec/team.hpp"

namespace mars::test {

namespace {
void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(std::string("exec team: ") + what);
}

struct counter {
    size_t calls = 0;
};

struct other_counter {
    size_t calls = 0;
};

// Every check for one kind of team; make(workers) builds one.
template <class Make>
void exercise(Make make) {
    for (size_t workers : {1, 2, 3, 8}) {
        auto owned = make(workers);
        mars::exec::team& team = *owned;
        check(team.size() == workers, "size");
        for (size_t n : {0, 1, 7, 1000})
            for (size_t chunk : {1, 4}) {
                std::vector<std::atomic<int>> visits(n);
                std::atomic<bool> bad_worker{false};
                team.for_each(
                    n,
                    [&](size_t i, size_t w) {
                        visits[i]++;
                        if (w >= workers)
                            bad_worker = true;
                    },
                    chunk);
                check(std::all_of(visits.begin(), visits.end(), [](auto& v) { return v == 1; }),
                      "for_each coverage");
                check(!bad_worker, "worker index");
            }
        // Blocks: worker w owns one contiguous range, ranges ascend with w.
        std::vector<size_t> owner(101, workers);
        team.for_blocks(owner.size(), [&](size_t i, size_t w) { owner[i] = w; });
        check(std::is_sorted(owner.begin(), owner.end()) && owner.back() < workers,
              "for_blocks contiguity");
        // run_on: fewer slots, region::size() reports them, blocks still cover everything.
        for (size_t slots : {size_t(1), (workers + 1) / 2, workers + 3}) {
            std::atomic<bool> bad_slot{false};
            std::vector<std::atomic<int>> covered(53);
            team.run_on(slots, [&](mars::exec::region& region) {
                const size_t used = std::min(slots, workers);
                if (region.size() != used || region.worker() >= used)
                    bad_slot = true;
                for (size_t i = covered.size() * region.worker() / region.size();
                     i < covered.size() * (region.worker() + 1) / region.size();
                     ++i)
                    covered[i]++;
            });
            check(!bad_slot &&
                      std::all_of(covered.begin(), covered.end(), [](auto& v) { return v == 1; }),
                  "run_on slots");
        }
        // Two shared loops in one region: each covers its items exactly once.
        std::vector<std::atomic<int>> a(64), b(37);
        team.run([&](mars::exec::region& region) {
            region.for_each(a.size(), [&](size_t i) { a[i]++; });
            region.for_each(
                b.size(), [&](size_t i) { b[i]++; }, 4);
        });
        check(std::all_of(a.begin(), a.end(), [](auto& v) { return v == 1; }) &&
                  std::all_of(b.begin(), b.end(), [](auto& v) { return v == 1; }),
              "shared loops");
        // A failing item: every body still returns, the first error is rethrown.
        std::atomic<int> finished{0};
        bool thrown = false;
        try {
            team.run([&](mars::exec::region& region) {
                region.for_each(100, [&](size_t i) {
                    if (i == 3)
                        throw std::runtime_error("item failure");
                });
                finished++;
            });
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        check(thrown && finished == int(workers), "failure propagation");
        // region::fail before a shared loop: the loop runs no items, the error is rethrown.
        std::atomic<int> ran{0};
        thrown = false;
        try {
            team.run([&](mars::exec::region& region) {
                region.fail(std::make_exception_ptr(std::domain_error("recorded")));
                region.for_each(50, [&](size_t) { ran++; });
            });
        } catch (const std::domain_error&) {
            thrown = true;
        }
        check(thrown && ran == 0, "region::fail");
        thrown = false;
        try {
            team.for_each(10, [](size_t i, size_t) {
                if (i == 9)
                    throw std::invalid_argument("last item");
            });
        } catch (const std::invalid_argument&) {
            thrown = true;
        }
        check(thrown, "for_each failure");
        // Scratch: per worker, per type, kept across calls; shared is one instance.
        for (int round = 0; round < 3; ++round)
            team.run([&](mars::exec::region& region) {
                region.local<counter>().calls++;
                region.local<other_counter>().calls += 10;
            });
        for (size_t w = 0; w < workers; ++w)
            check(team.local<counter>(w).calls == 3 && team.local<other_counter>(w).calls == 30,
                  "local scratch");
        check(&team.shared<counter>() == &team.shared<counter>(), "shared identity");
        check(&team.shared<counter>() != &team.local<counter>(0), "shared vs local");
        // Two teams do not share scratch.
        auto second = make(workers);
        check(second->template local<counter>(0).calls == 0, "team isolation");
        // Nested calls run.
        thrown = false;
        std::atomic<int> nested{0};
        try {
            team.run([&](mars::exec::region&) {
                second->for_each(4, [&](size_t, size_t) { nested++; });
            });
        } catch (const std::logic_error&) {
            thrown = true;
        }
        check(!thrown && nested == int(4 * workers), "nested call");
    }
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    exercise([](size_t w) { return std::make_unique<mars::exec::team>(w); });
    for (size_t pool_workers : {0, 1, 3, 7}) {
        mars::exec::pool pool({pool_workers});
        exercise([&](size_t w) { return std::make_unique<mars::exec::team>(pool, w); });
        // Concurrent callers sharing the pool, with priorities.
        std::vector<std::thread> callers;
        std::atomic<bool> bad{false};
        for (int c = 0; c < 4; ++c)
            callers.emplace_back([&, c] {
                mars::exec::team team(pool, 4);
                team.set_priority(uint64_t(c));
                for (int round = 0; round < 200; ++round) {
                    std::vector<std::atomic<int>> seen(97);
                    team.for_each(
                        seen.size(), [&](size_t i, size_t) { seen[i]++; }, 3);
                    for (auto& v : seen)
                        if (v != 1)
                            bad = true;
                }
            });
        for (auto& t : callers)
            t.join();
        check(!bad, "concurrent callers");
        const auto st = pool.stats();
        check(st.slots >= st.caller_slots && (pool_workers || st.caller_slots == st.slots),
              "pool counters");
    }
    bool thrown = false;
    try {
        mars::exec::team empty(0);
    } catch (const std::invalid_argument&) {
        thrown = true;
    }
    check(thrown, "zero workers");
    {  // Wider than a pool job: calls run on at most kMaxSlots workers, every item once.
        const mars::exec::team wide(300);
        std::vector<std::atomic<int>> seen(1000);
        std::atomic<size_t> widest{0};
        wide.run([&](mars::exec::region& region) {
            size_t seen_size = widest.load();
            while (region.size() > seen_size &&
                   !widest.compare_exchange_weak(seen_size, region.size()))
                ;
            region.for_each(seen.size(), [&](size_t i) { seen[i]++; });
        });
        check(widest == mars::exec::pool::kMaxSlots, "wide team region size");
        for (auto& v : seen)
            check(v == 1, "wide team coverage");
    }
    mars::print_line(
        "exec::team loops, blocks, shared loops, failures, scratch, nesting and wide-team checks "
        "passed");
}
