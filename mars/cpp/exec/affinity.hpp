#pragma once
// CPU affinity helpers for pinning query threads.
#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <fstream>
#include <map>
#include <string>
#include <vector>

namespace mars::exec {
// The CPUs this process may use, in order.
inline std::vector<int> allowed_cpus() {
    cpu_set_t allowed;
    sched_getaffinity(0, sizeof(allowed), &allowed);
    std::vector<int> cpus;
    for (int c = 0; c < CPU_SETSIZE; ++c)
        if (CPU_ISSET(c, &allowed))
            cpus.push_back(c);
    return cpus;
}

// The allowed CPUs grouped by physical core, so hyperthread siblings share a group (read from
// /sys/.../topology/core_id and physical_package_id). Cores in order of their lowest CPU, each
// core's CPUs ascending.
inline std::vector<std::vector<int>> allowed_cores() {
    std::map<std::pair<int, int>, std::vector<int>> by_core;
    for (int c : allowed_cpus()) {
        auto read = [c](const char* what) {
            std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/" +
                             what);
            int v = -1;
            in >> v;
            return v;
        };
        by_core[{read("physical_package_id"), read("core_id")}].push_back(c);
    }
    std::vector<std::vector<int>> cores;
    for (auto& [key, cpus] : by_core)
        cores.push_back(std::move(cpus));
    std::sort(cores.begin(), cores.end());
    return cores;
}

// Pins the calling thread to one CPU.
inline void pin_current_thread(int cpu) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(cpu, &one);
    pthread_setaffinity_np(pthread_self(), sizeof(one), &one);
}
}  // namespace mars::exec
