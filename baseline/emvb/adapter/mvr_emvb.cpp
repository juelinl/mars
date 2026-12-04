// mvr_emvb: EMVB single-query latency over our query files, in the output format every search.sh prints.
//
//   mvr_emvb --index DIR --queries QUERIES.bin --plan PLAN [--first 0] [--nq N] [--passes 1] [--warmup 20]
//            [--k 100] [--cpu C] [--tsv PREFIX] > OUT
//   mvr_emvb ... --workers W [--cpus 0-23]          (optional multi-process mode, see the end of this comment)
//
// EMVB's own protocol (src/perf_emvb.cpp and its README): one process, one thread, one query at a time. The search
// is upstream's: one DocumentScorer (include/DocumentScorer.hpp, with patches 01-04) and, per query, the four phase
// calls of perf_emvb.cpp in the same order with the same arguments. What this driver adds:
//   - queries come from our queries.bin (int32 Q, L, D; float32[Q][L][D]); rows [first, first + nq). L must be 32
//     (EMVB keeps one 32-bit word per centroid). If DIR/opq_matrix.npy exists (D x D, row-major A), each query row q
//     is replaced by A q once at load, as the upstream notebook does for OPQ indexes (not timed, like upstream);
//   - a plan file: one setting per line, "ID NPROBE THRESH N_DOC_TO_SCORE OUT_SECOND_STAGE THRESH_QUERY"
//     (upstream's -nprobe -thresh -n-doc-to-score -out-second-stage -thresh-query); '#' starts a comment;
//   - per setting: --warmup W untimed queries first (rows first .. first + W - 1, results discarded), then P passes
//     over the nq queries; --cpu C pins the process to core C;
//   - per query: {"query": first + i, "config": ID, "pass": p, "ids": [...], "scores": [...], "ms": ..., "stages":
//     {routing, list_merge, hit_frequency, second_stage, scoring: {"ms": ...}}} (per-stage ms; ms =
//     the span perf_emvb times: phase 1 start to
//     phase 4 end; stages split it, in ms: phase 1 up to the chosen probes (patch 05's time point), phase 1's union of
//     the probed centroids' document lists, then phases 2, 3 and 4; clock reads only, results unchanged), then one "[RUN] ... mean_ms= qps=" line per (setting,
//     pass), qps = nq / pass wall time; script/py/summarize.py scores the output. --tsv PREFIX also writes
//     PREFIX.ID.pP.tsv in perf_emvb's -out-file format (qid TAB doc TAB rank TAB score, qid = first + i), for the
//     byte-for-byte check against perf_emvb.
// Multi-process mode (--workers W > 1; not EMVB's protocol, kept for a throughput comparison like PLAID's --share):
// the index is loaded once, then W single-threaded worker processes are forked (index pages shared copy-on-write;
// the per-query scratch inside DocumentScorer becomes private per worker). Worker w serves queries i = w, w + W, ...
// and is pinned to the w-th core of --cpus (unpinned without it). Per setting, every worker first runs --warmup
// untimed queries of its own share; each pass then starts all workers together and ends when the last one is done:
// wall_ms in [RUN] spans that, qps = nq / wall, and per-query ms is still each query's own single-thread time.
// Results and output format are the same as with one process (checked byte for byte, README.md).
#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <queue>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>
#include <omp.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cnpy.h>

#include "DocumentScorer.hpp"

using namespace std;

struct Setting {
    string id;
    size_t nprobe, n_doc_to_score, out_second_stage;
    float thresh, thresh_query;
};

static vector<Setting> read_plan(const string &path) {
    vector<Setting> plan;
    ifstream f(path);
    if (!f) { cerr << "cannot read plan " << path << "\n"; exit(2); }
    string line;
    while (getline(f, line)) {
        line = line.substr(0, line.find('#'));
        istringstream ss(line);
        Setting s;
        if (!(ss >> s.id)) continue;
        if (!(ss >> s.nprobe >> s.thresh >> s.n_doc_to_score >> s.out_second_stage >> s.thresh_query)) {
            cerr << "bad plan line: " << line << "\n"; exit(2);
        }
        plan.push_back(s);
    }
    return plan;
}

static double peak_rss_gib(int who = RUSAGE_SELF) {
    struct rusage ru;
    getrusage(who, &ru);
    return ru.ru_maxrss / 1048576.0;
}

static vector<int> parse_cpus(const string &s) {  // "0-23,48-71"
    vector<int> cpus;
    stringstream ss(s);
    string part;
    while (getline(ss, part, ',')) {
        if (part.empty()) continue;
        auto dash = part.find('-');
        int a = stoi(part.substr(0, dash)), b = dash == string::npos ? a : stoi(part.substr(dash + 1));
        for (int c = a; c <= b; c++) cpus.push_back(c);
    }
    return cpus;
}

template <typename T> static T *shared_array(size_t n) {  // visible to the parent after fork (MAP_SHARED)
    void *p = mmap(nullptr, max<size_t>(1, n * sizeof(T)), PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) { perror("mmap"); exit(1); }
    return static_cast<T *>(p);
}

static void write_all(int fd, const void *buf, size_t n) {
    const char *p = static_cast<const char *>(buf);
    while (n) {
        ssize_t w = write(fd, p, n);
        if (w < 0) { if (errno == EINTR) continue; perror("write"); exit(1); }
        p += w; n -= w;
    }
}

static void read_all(int fd, void *buf, size_t n) {
    char *p = static_cast<char *>(buf);
    while (n) {
        ssize_t r = read(fd, p, n);
        if (r < 0) { if (errno == EINTR) continue; perror("read"); exit(1); }
        if (r == 0) { cerr << "worker pipe closed\n"; exit(1); }
        p += r; n -= r;
    }
}

int main(int argc, char **argv) {
    omp_set_num_threads(1);  // as perf_emvb: one thread per query
    string index_dir, queries_path, plan_path, doclens_path, tsv_prefix, cpus_arg;
    size_t first = 0, nq_req = SIZE_MAX, passes = 1, k = 100, warmup = 20, workers = 1;
    int cpu = -1;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        auto val = [&]() -> string {
            if (i + 1 >= argc) { cerr << a << " needs a value\n"; exit(2); }
            return argv[++i];
        };
        if (a == "--index") index_dir = val();
        else if (a == "--queries") queries_path = val();
        else if (a == "--plan") plan_path = val();
        else if (a == "--doclens") doclens_path = val();
        else if (a == "--first") first = stoull(val());
        else if (a == "--nq") nq_req = stoull(val());
        else if (a == "--passes") passes = stoull(val());
        else if (a == "--warmup") warmup = stoull(val());
        else if (a == "--k") k = stoull(val());
        else if (a == "--cpu") cpu = stoi(val());
        else if (a == "--tsv") tsv_prefix = val();
        else if (a == "--workers") workers = stoull(val());
        else if (a == "--cpus") cpus_arg = val();
        else { cerr << "unknown argument " << a << "\n"; return 2; }
    }
    if (index_dir.empty() || queries_path.empty() || plan_path.empty() || passes < 1 || workers < 1) {
        cerr << "usage: mvr_emvb --index DIR --queries Q.bin --plan PLAN [--first F] [--nq N] [--passes P] [--warmup W]"
                " [--k K] [--cpu C] [--tsv PREFIX] [--doclens DIR/doclens.npy] [--workers W [--cpus LIST]]\n";
        return 2;
    }
    if (doclens_path.empty()) doclens_path = index_dir + "/doclens.npy";
    auto plan = read_plan(plan_path);
    auto cpus = parse_cpus(cpus_arg);
    if (cpu < 0 && workers == 1 && !cpus.empty()) cpu = cpus[0];  // one process: --cpus means its core
    if (cpu >= 0) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu, &set);
        if (sched_setaffinity(0, sizeof(set), &set)) { perror("sched_setaffinity"); return 1; }
    }

    // queries
    FILE *qf = fopen(queries_path.c_str(), "rb");
    if (!qf) { perror(queries_path.c_str()); return 1; }
    int32_t hdr[3];
    if (fread(hdr, 4, 3, qf) != 3) { cerr << "bad queries header\n"; return 1; }
    size_t Q = hdr[0], L = hdr[1], D = hdr[2];
    if (L != 32) { cerr << "EMVB needs 32 query vectors, file has " << L << "\n"; return 1; }
    if (first >= Q) { cerr << "--first beyond " << Q << " queries\n"; return 1; }
    size_t nq = min(nq_req, Q - first);
    const size_t vpq = L * D;
    vector<float> qdata(nq * vpq);
    fseeko(qf, 12 + (off_t)(first * vpq * 4), SEEK_SET);
    if (fread(qdata.data(), 4, qdata.size(), qf) != qdata.size()) { cerr << "short queries file\n"; return 1; }
    fclose(qf);
    bool opq = false;
    {
        string opq_path = index_dir + "/opq_matrix.npy";
        if (FILE *t = fopen(opq_path.c_str(), "rb")) {
            fclose(t);
            cnpy::NpyArray A = cnpy::npy_load(opq_path);
            if (A.shape.size() != 2 || A.shape[0] != D || A.shape[1] != D) { cerr << "opq_matrix shape\n"; return 1; }
            const float *a = A.data<float>();
            vector<float> row(D);
            for (size_t r = 0; r < nq * L; r++) {
                float *q = &qdata[r * D];
                for (size_t o = 0; o < D; o++) {
                    double s = 0;
                    for (size_t j = 0; j < D; j++) s += (double)a[o * D + j] * q[j];
                    row[o] = (float)s;
                }
                copy(row.begin(), row.end(), q);
            }
            opq = true;
        }
    }

    auto t_load = chrono::steady_clock::now();
    DocumentScorer document_scorer(doclens_path, index_dir, L);
    double load_s = chrono::duration<double>(chrono::steady_clock::now() - t_load).count();
    printf("{\"config\": {\"engine\": \"emvb\", \"upstream\": \"CosimoRulli/emvb@3d0f014+patches01-04\", \"index\": \"%s\", "
           "\"threads\": 1, \"workers\": %zu, \"cpu\": %d, \"cpus\": \"%s\", \"k\": %zu, \"first\": %zu, \"queries\": %zu, "
           "\"passes\": %zu, \"warmup\": %zu, \"opq\": %s}}\n",
           index_dir.c_str(), workers, cpu, cpus_arg.c_str(), k, first, nq, passes, warmup, opq ? "true" : "false");
    printf("[LOAD] seconds=%.1f peak_rss_gib=%.2f\n", load_s, peak_rss_gib());
    fflush(stdout);

    uint32_t *res_ids = shared_array<uint32_t>(nq * k);
    float *res_scores = shared_array<float>(nq * k);
    int32_t *res_n = shared_array<int32_t>(nq);
    double *res_ms = shared_array<double>(nq);
    double *res_stage = shared_array<double>(nq * 5);  // per-phase ms (Figure 1a stage breakdown)
    auto run = [&](const Setting &s, size_t i, bool keep) {
        auto start = chrono::high_resolution_clock::now();
        globalIdxType q_start = i * vpq;
        // the four phases exactly as src/perf_emvb.cpp main()
        auto candidate_docs = document_scorer.find_candidate_docs(qdata.data(), q_start, s.nprobe, s.thresh);
        auto t1 = chrono::high_resolution_clock::now();
        auto selected_docs = document_scorer.compute_hit_frequency(candidate_docs, s.thresh, s.n_doc_to_score);
        auto t2 = chrono::high_resolution_clock::now();
        auto selected_docs_2nd = document_scorer.second_stage_filtering(qdata.data(), q_start, selected_docs, s.out_second_stage);
        auto t3 = chrono::high_resolution_clock::now();
        auto query_res = document_scorer.compute_topk_documents_selected(qdata.data(), q_start, selected_docs_2nd, k, s.thresh_query);
        auto t4 = chrono::high_resolution_clock::now();
        auto elapsed = chrono::duration_cast<chrono::nanoseconds>(t4 - start).count();
        if (!keep) return;
        size_t n = min(k, query_res.size());
        for (size_t r = 0; r < n; r++) {
            res_ids[i * k + r] = (uint32_t)get<0>(query_res[r]);
            res_scores[i * k + r] = get<1>(query_res[r]);
        }
        res_n[i] = (int32_t)n;
        res_ms[i] = elapsed / 1e6;
        res_stage[i * 5 + 0] = chrono::duration<double, milli>(document_scorer.t_probes_chosen - start).count();
        res_stage[i * 5 + 1] = chrono::duration<double, milli>(t1 - document_scorer.t_probes_chosen).count();
        res_stage[i * 5 + 2] = chrono::duration<double, milli>(t2 - t1).count();
        res_stage[i * 5 + 3] = chrono::duration<double, milli>(t3 - t2).count();
        res_stage[i * 5 + 4] = chrono::duration<double, milli>(t4 - t3).count();
    };

    // multi-process mode: W forked workers; command {setting, pass} (pass -1 = warm-up, setting -1 = exit)
    int done_pipe[2] = {-1, -1};
    vector<int> cmd_fd;
    vector<pid_t> pids;
    if (workers > 1) {
        if (pipe(done_pipe)) { perror("pipe"); return 1; }
        for (size_t w = 0; w < workers; w++) {
            int cp[2];
            if (pipe(cp)) { perror("pipe"); return 1; }
            fflush(stdout);
            pid_t pid = fork();
            if (pid < 0) { perror("fork"); return 1; }
            if (pid == 0) {
                close(cp[1]);
                close(done_pipe[0]);
                if (!cpus.empty()) {
                    cpu_set_t set;
                    CPU_ZERO(&set);
                    CPU_SET(cpus[w % cpus.size()], &set);
                    sched_setaffinity(0, sizeof(set), &set);
                }
                int32_t cmd[2];
                for (;;) {
                    read_all(cp[0], cmd, sizeof(cmd));
                    if (cmd[0] < 0) break;
                    const Setting &s = plan[cmd[0]];
                    if (cmd[1] < 0) {
                        size_t n = 0;
                        for (size_t i = w; i < nq && n < warmup; i += workers, n++) run(s, i, false);
                    } else {
                        for (size_t i = w; i < nq; i += workers) run(s, i, true);
                    }
                    char c = 1;
                    write_all(done_pipe[1], &c, 1);
                }
                _exit(0);
            }
            close(cp[0]);
            cmd_fd.push_back(cp[1]);
            pids.push_back(pid);
        }
        close(done_pipe[1]);
    }
    auto dispatch = [&](int32_t si, int32_t p) {  // all workers run (setting si, pass p); returns when all are done
        int32_t cmd[2] = {si, p};
        for (int fd : cmd_fd) write_all(fd, cmd, sizeof(cmd));
        for (size_t w = 0; w < workers; w++) { char c; read_all(done_pipe[0], &c, 1); }
    };

    for (size_t si = 0; si < plan.size(); si++) {
        const Setting &s = plan[si];
        if (workers > 1) dispatch((int32_t)si, -1);
        else
            for (size_t i = 0; i < min(warmup, nq); i++) run(s, i, false);
        for (size_t p = 0; p < passes; p++) {
            fill(res_n, res_n + nq, -1);
            auto t0 = chrono::steady_clock::now();
            if (workers > 1) dispatch((int32_t)si, (int32_t)p);
            else
                for (size_t i = 0; i < nq; i++) run(s, i, true);
            double wall_ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t0).count();
            double sum_ms = 0;
            size_t short_q = 0;
            ofstream tsv;
            if (!tsv_prefix.empty()) tsv.open(tsv_prefix + "." + s.id + ".p" + to_string(p) + ".tsv");
            for (size_t i = 0; i < nq; i++) {
                int32_t n = res_n[i];
                if (n < 0) { cerr << "query " << first + i << " has no result\n"; return 1; }
                sum_ms += res_ms[i];
                if ((size_t)n < k) short_q++;
                ostringstream o;
                o << "{\"query\": " << first + i << ", \"config\": \"" << s.id << "\", \"pass\": " << p << ", \"ids\": [";
                for (int r = 0; r < n; r++) o << (r ? ", " : "") << res_ids[i * k + r];
                o << "], \"scores\": [";
                char b[32];
                for (int r = 0; r < n; r++) { snprintf(b, sizeof b, "%.4f", res_scores[i * k + r]); o << (r ? ", " : "") << b; }
                snprintf(b, sizeof b, "%.3f", res_ms[i]);
                o << "], \"ms\": " << b << ", \"stages\": {";
                static const char *stage_names[5] = {"routing", "list_merge", "hit_frequency", "second_stage", "scoring"};
                for (int j = 0; j < 5; j++) { snprintf(b, sizeof b, "%.3f", res_stage[i * 5 + j]); o << (j ? ", " : "") << "\"" << stage_names[j] << "\": {\"ms\": " << b << "}"; }
                o << "}}\n";
                fputs(o.str().c_str(), stdout);
                if (tsv.is_open())  // perf_emvb's formatting: out_file << qid << "\t" << doc << "\t" << rank << "\t" << score << endl
                    for (int r = 0; r < n; r++)
                        tsv << first + i << "\t" << (size_t)res_ids[i * k + r] << "\t" << r + 1 << "\t" << res_scores[i * k + r] << endl;
            }
            printf("[RUN] mode=emvb config=%s pass=%zu queries=%zu threads=1 workers=%zu wall_ms=%.1f mean_ms=%.3f qps=%.2f "
                   "short=%zu nprobe=%zu thresh=%g n_doc_to_score=%zu out_second_stage=%zu thresh_query=%g\n",
                   s.id.c_str(), p, nq, workers, wall_ms, sum_ms / nq, 1e3 * nq / wall_ms, short_q, s.nprobe, s.thresh,
                   s.n_doc_to_score, s.out_second_stage, s.thresh_query);
            fflush(stdout);
        }
    }
    int bad = 0;
    for (size_t w = 0; w < cmd_fd.size(); w++) {
        int32_t cmd[2] = {-1, -1};
        write_all(cmd_fd[w], cmd, sizeof(cmd));
        close(cmd_fd[w]);
    }
    for (auto pid : pids) {
        int st = 0;
        waitpid(pid, &st, 0);
        bad += !(WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }
    if (workers > 1)
        printf("[END] peak_rss_gib=%.2f worker_peak_rss_gib=%.2f failed_workers=%d\n", peak_rss_gib(),
               peak_rss_gib(RUSAGE_CHILDREN), bad);
    else
        printf("[END] peak_rss_gib=%.2f\n", peak_rss_gib());
    return bad ? 1 : 0;
}
