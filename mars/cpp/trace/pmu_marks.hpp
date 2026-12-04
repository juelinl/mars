#pragma once
// Hardware counters per search phase (mars_search --pmu-events; Section 7.3's merge study): per
// thread, user mode, cycles, instructions and three configured events, summed over every thread
// that ran a phase (the query, the IVF scan, the merge, and the scan's appends to the merge's
// input). Each thread opens its own counter group on first use (thread_local state); a thread's
// counts move into the process totals when it exits, and take() adds the live threads' counts, so
// the [PMU] line after a pass of concurrent lanes covers every lane. Off (no system calls) unless
// configure() was given events.
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

namespace mars::pmu {
constexpr int N = 5;
enum slot {
    query = 0,
    scan = 1,
    reduce = 2,
    append = 3,
    slots = 4
};
struct snap {
    uint64_t v[N] = {};
    pid_t tid = 0;
};
struct counts {
    uint64_t acc[slots][N] = {};
    uint64_t calls[slots] = {};
    uint64_t foreign = 0;
    void add(const counts& o) {
        for (int s = 0; s < slots; ++s) {
            calls[s] += o.calls[s];
            for (int i = 0; i < N; ++i)
                acc[s][i] += o.acc[s][i];
        }
        foreign += o.foreign;
    }
};
struct state;
struct registry {
    std::mutex m;
    std::vector<state*> live;
    counts done;  // threads that exited
    int threads = 0;
};
inline registry& reg() {
    static registry r;
    return r;
}
// The three configured events: perf_event types and configs (configure).
struct event_config {
    bool on = false;
    uint32_t types[3] = {};
    uint64_t configs[3] = {};
};
inline event_config& events() {
    static event_config e;
    return e;
}
// Turns the counters on with three events "E1,E2,E3": raw configs (umask << 8 | event, hex or
// decimal) or l1d (generic L1D read misses). Call before the search threads start.
inline void configure(const std::string& list) {
    auto& e = events();
    e.on = !list.empty();
    std::string rest = list;
    for (int i = 0; i < 3 && e.on; ++i) {
        const auto comma = rest.find(',');
        const std::string x = rest.substr(0, comma);
        rest = comma == std::string::npos ? "" : rest.substr(comma + 1);
        if (x == "l1d")
            e.types[i] = PERF_TYPE_HW_CACHE, e.configs[i] = 0x10000;
        else
            e.types[i] = PERF_TYPE_RAW, e.configs[i] = std::strtoull(x.c_str(), nullptr, 0);
    }
}
inline bool configured() {
    return events().on;
}
struct state {
    int fds[N] = {-1, -1, -1, -1, -1};
    bool tried = false, on = false;
    pid_t tid = 0;
    counts c;
    ~state() {
        if (!on)
            return;
        auto& r = reg();
        std::lock_guard<std::mutex> g(r.m);
        r.done.add(c);
        r.live.erase(std::remove(r.live.begin(), r.live.end(), this), r.live.end());
        for (int fd : fds)
            if (fd >= 0)
                close(fd);
    }
};
inline state& st() {
    thread_local state s;
    return s;
}
inline bool enabled() {
    auto& s = st();
    if (s.tried)
        return s.on;
    s.tried = true;
    const auto& e = events();
    if (!e.on)
        return false;
    uint32_t types[N] = {
        PERF_TYPE_HARDWARE, PERF_TYPE_HARDWARE, e.types[0], e.types[1], e.types[2]};
    uint64_t configs[N] = {PERF_COUNT_HW_CPU_CYCLES,
                           PERF_COUNT_HW_INSTRUCTIONS,
                           e.configs[0],
                           e.configs[1],
                           e.configs[2]};
    for (int i = 0; i < N; ++i) {
        perf_event_attr a;
        std::memset(&a, 0, sizeof a);
        a.size = sizeof a;
        a.type = types[i];
        a.config = configs[i];
        a.disabled = i == 0;
        a.exclude_kernel = 1;
        a.exclude_hv = 1;
        a.read_format = PERF_FORMAT_GROUP;
        s.fds[i] = int(syscall(__NR_perf_event_open, &a, 0, -1, i ? s.fds[0] : -1, 0));
        if (s.fds[i] < 0) {
            std::perror("--pmu-events: perf_event_open");
            for (int j = 0; j < i; ++j)
                close(s.fds[j]), s.fds[j] = -1;
            return false;
        }
    }
    ioctl(s.fds[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP);
    s.tid = pid_t(syscall(SYS_gettid));
    s.on = true;
    auto& r = reg();
    std::lock_guard<std::mutex> g(r.m);
    r.live.push_back(&s);
    if (r.threads++ == 0)
        std::fprintf(stderr,
                     "[PMU] events 0x%llx 0x%llx 0x%llx (first thread %d)\n",
                     (unsigned long long)configs[2],
                     (unsigned long long)configs[3],
                     (unsigned long long)configs[4],
                     int(s.tid));
    return true;
}
inline snap now() {
    struct {
        uint64_t nr;
        uint64_t v[N];
    } buf{};
    snap r;
    r.tid = st().tid;
    if (read(st().fds[0], &buf, sizeof buf) > 0)
        for (int i = 0; i < N; ++i)
            r.v[i] = buf.v[i];
    return r;
}
inline snap begin() {
    return enabled() ? now() : snap{};
}
inline void end(int slot, const snap& b) {
    auto& s = st();
    if (!s.on)
        return;
    if (b.tid != s.tid) {
        ++s.c.foreign;  // begun on another thread: its counts are not this thread's
        return;
    }
    const snap n = now();
    ++s.c.calls[slot];
    for (int i = 0; i < N; ++i)
        s.c.acc[slot][i] += n.v[i] - b.v[i];
}
// The calling thread's counts (run_sequential's per-query rows) and their reset.
inline const counts& mine() {
    return st().c;
}
inline void reset() {
    st().c = counts{};
}
// Every thread's counts since the last take(), then zeroed (call while the lanes are idle).
inline counts take(int* threads = nullptr) {
    auto& r = reg();
    std::lock_guard<std::mutex> g(r.m);
    counts t = r.done;
    r.done = counts{};
    for (state* s : r.live) {
        t.add(s->c);
        s->c = counts{};
    }
    if (threads)
        *threads = r.threads;
    return t;
}
}  // namespace mars::pmu
