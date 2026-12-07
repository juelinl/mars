#pragma once
// An index's tuning file, INDEX/tuning.json (.agents/formats.md): what mars_tune measured, read by
// mars_search. It holds the fitted gamma of the adaptive shortlist and, per placement (tiers), k
// and query length, the fastest setting found for each recall target.
#include <cstddef>
#include <string>
#include <vector>

namespace mars::search {
// The fastest setting found for one recall target.
struct tuned_setting {
    double target = 0, required = 0;  // required: target + margin, the training recall asked for
    size_t nprobe = 0, k_doc = 0;
    double c_shortlist = 0;
    double recall = 0, qps = 0;  // measured on the training queries
};

// One mars_tune run: a placement, k and query length, the conditions it ran under, and its
// settings.
struct tuning_entry {
    std::string tiers;  // e.g. "ram,ram,ssd"
    size_t k = 100;
    size_t query_tokens = 32;  // token embeddings per query (16, 32 or 64)
    double gamma = 0.23;       // the gamma the settings were tuned with
    double margin = 0;
    size_t queries = 0, threads = 0, lanes = 0;
    std::string kernels;
    std::vector<tuned_setting> settings;  // by target, reachable targets only
};

struct tuning_file {
    double gamma = 0;       // the fitted gamma; 0: none fitted
    std::string gamma_fit;  // the fit and its check (calibration.hpp describe)
    std::vector<tuning_entry> entries;
};

// INDEX/tuning.json.
std::string tuning_path(const std::string& index_dir);
// The file at `path`; an empty tuning_file when there is none.
tuning_file read_tuning(const std::string& path);
// Writes `t` (to a temporary file, then renamed over `path`).
void write_tuning(const std::string& path, const tuning_file& file);
// Replaces the entry with e's tiers, k and query length, or adds it.
void put_entry(tuning_file& file, const tuning_entry& entry);
// The entry for these tiers, k and query length; null when there is none.
const tuning_entry* find_entry(const tuning_file& file,
                               const std::string& tiers,
                               size_t k,
                               size_t query_tokens);
// The setting for `target`: the fastest among those tuned for a target >= `target`. Throws
// listing the tuned targets when there is none.
const tuned_setting& pick_setting(const tuning_entry& entry, double target);
}  // namespace mars::search
