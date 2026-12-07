#pragma once
// Tuning an index: the fastest search setting (n_probe, K_doc, C_shortlist) for each recall
// target, measured on training queries with their ground truth, in the placement and execution
// the index is open with (mars::index::tune and mars_tune).
//
// A setting qualifies for target T when its Recall@k on the training queries is at least
// T + min(margin, (1 - T) / 10). Recall depends only on the setting (and the placement), so every
// setting is run once and remembered; speed is the pass's measured throughput (queries per
// second). The search: gamma (given, the index's fitted one, or fitted on up to 500 queries), a
// coarse grid on a sample of the queries, a coordinate descent per target from the fastest coarse
// pairs, each end's exact n_probe on every query, and interleaved repeats of close finalists. It
// logs its progress ([GAMMA], [TUNE-START], [TUNE] lines; core/log.hpp).
#include <cstddef>
#include <map>
#include <string>
#include <vector>
#include "search/tuning.hpp"

namespace mars::api {
class engine;

struct tune_request {
    size_t k = 100;               // Recall@k and results per query
    size_t query_tokens = 32;     // token embeddings per query: 16, 32 or 64
    std::vector<double> targets;  // sorted, distinct, each in (0, 1]
    double margin = 0.005;
    // The finalists are measured this many more times, interleaved; the median decides.
    size_t repeats = 3;
    // auto (the index's fitted gamma, else fit it), fit, or a positive number.
    std::string gamma = "auto";
    std::string gamma_source = "given";  // logged for a given gamma
    std::string tiers;                   // the placement, for the log and the tuning entry
};

struct tuned_target {
    double target = 0, required = 0;
    bool reachable = false;
    std::string why;  // when unreachable
    size_t nprobe = 0, k_doc = 0;
    double c_shortlist = 0, recall = 0, qps = 0;
};

struct tune_outcome {
    double gamma = 0;  // the gamma the settings were tuned with
    bool fitted = false;
    std::string path;                   // the index's tuning file
    search::tuning_file file;           // as read, with the gamma fitted now when fitted
    std::vector<tuned_target> targets;  // in request.targets' order
    size_t queries = 0, settings = 0, passes = 0, full_passes = 0, sample = 0;
};

// Tunes on the queries `rows` (query r at queries + r x options.query_tokens x dim);
// ground_truth[r]: its exact top documents, best first, at least k.
tune_outcome tune(const engine& eng,
                  const std::string& index_path,
                  const float* queries,
                  size_t dim,
                  std::vector<size_t> rows,
                  std::map<size_t, std::vector<size_t>> ground_truth,
                  const tune_request& options);

// The outcome as an entry of the tuning file (its reachable targets).
search::tuning_entry tuning_entry_of(const tune_outcome& outcome,
                                     const tune_request& options,
                                     size_t threads,
                                     size_t lanes,
                                     const std::string& kernels);
}  // namespace mars::api
