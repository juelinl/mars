// An index's tuning file (search/tuning.hpp).
#include "search/tuning.hpp"
#include <fmt/format.h>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include "core/json.hpp"

using namespace fmt::literals;

namespace mars::search {
namespace {
constexpr const char* kFormat = "mars-tuning-1";
}

std::string tuning_path(const std::string& index_dir) {
    return (std::filesystem::path(index_dir) / "tuning.json").string();
}

tuning_file read_tuning(const std::string& path) {
    tuning_file file;
    std::ifstream in(path);
    if (!in)
        return file;
    std::stringstream text;
    text << in.rdbuf();
    try {
        const auto root = json::parse(text.str());
        if (root.at("format").str() != kFormat)
            throw std::runtime_error("format is not " + std::string(kFormat));
        if (root.has("gamma"))
            file.gamma = root.at("gamma").num();
        if (root.has("gamma_fit"))
            file.gamma_fit = root.at("gamma_fit").str();
        if (root.has("entries"))
            for (const auto& entry_json : root.at("entries").items) {
                tuning_entry entry;
                entry.tiers = entry_json.at("tiers").str();
                entry.k = entry_json.at("k").u64();
                // Files from before 64- and 16-token queries hold 32-token entries only.
                if (entry_json.has("query_tokens"))
                    entry.query_tokens = entry_json.at("query_tokens").u64();
                entry.gamma = entry_json.at("gamma").num();
                entry.margin = entry_json.at("margin").num();
                entry.queries = entry_json.at("queries").u64();
                entry.threads = entry_json.at("threads").u64();
                entry.lanes = entry_json.at("lanes").u64();
                entry.kernels = entry_json.at("kernels").str();
                for (const auto& setting_json : entry_json.at("settings").items) {
                    tuned_setting setting;
                    setting.target = setting_json.at("target").num();
                    setting.required = setting_json.at("required").num();
                    setting.nprobe = setting_json.at("nprobe").u64();
                    setting.k_doc = setting_json.at("k_doc").u64();
                    setting.c_shortlist = setting_json.at("c_shortlist").num();
                    setting.recall = setting_json.at("recall").num();
                    setting.qps = setting_json.at("qps").num();
                    entry.settings.push_back(setting);
                }
                file.entries.push_back(entry);
            }
    } catch (const std::exception& entry_json) {
        throw std::runtime_error(path + ": " + entry_json.what());
    }
    return file;
}

void write_tuning(const std::string& path, const tuning_file& file) {
    std::string out = fmt::format(
        "{{\"format\": \"{format}\",\n \"gamma\": {gamma:.6g},\n"
        " \"gamma_fit\": {fit},\n \"entries\": [",
        "format"_a = kFormat,
        "gamma"_a = file.gamma,
        "fit"_a = json::quote(file.gamma_fit));
    for (size_t i = 0; i < file.entries.size(); ++i) {
        const auto& entry = file.entries[i];
        out += fmt::format(
            "{sep}\n  {{\"tiers\": \"{tiers}\", \"k\": {k}, \"query_tokens\": {tokens}, "
            "\"gamma\": {gamma:.6g}, "
            "\"margin\": {margin:g}, \"queries\": {queries}, \"threads\": {threads}, "
            "\"lanes\": {lanes}, \"kernels\": {kernels},\n   \"settings\": [",
            "sep"_a = i ? "," : "",
            "tiers"_a = entry.tiers,
            "k"_a = entry.k,
            "tokens"_a = entry.query_tokens,
            "gamma"_a = entry.gamma,
            "margin"_a = entry.margin,
            "queries"_a = entry.queries,
            "threads"_a = entry.threads,
            "lanes"_a = entry.lanes,
            "kernels"_a = json::quote(entry.kernels));
        for (size_t j = 0; j < entry.settings.size(); ++j) {
            const auto& setting = entry.settings[j];
            out += fmt::format(
                "{sep}\n    {{\"target\": {target:g}, \"required\": {required:g}, "
                "\"nprobe\": {nprobe}, \"k_doc\": {k_doc}, \"c_shortlist\": {c:g}, "
                "\"recall\": {recall:.4f}, \"qps\": {qps:.1f}}}",
                "sep"_a = j ? "," : "",
                "target"_a = setting.target,
                "required"_a = setting.required,
                "nprobe"_a = setting.nprobe,
                "k_doc"_a = setting.k_doc,
                "c"_a = setting.c_shortlist,
                "recall"_a = setting.recall,
                "qps"_a = setting.qps);
        }
        out += "]}";
    }
    out += "]}\n";
    const std::string tmp = path + ".tmp";
    {
        std::ofstream output(tmp);
        output << out;
        if (!output)
            throw std::runtime_error("cannot write " + tmp);
    }
    std::filesystem::rename(tmp, path);
}

void put_entry(tuning_file& file, const tuning_entry& entry) {
    for (auto& existing : file.entries)
        if (existing.tiers == entry.tiers && existing.k == entry.k &&
            existing.query_tokens == entry.query_tokens) {
            existing = entry;
            return;
        }
    file.entries.push_back(entry);
}

const tuning_entry* find_entry(const tuning_file& file,
                               const std::string& tiers,
                               size_t k,
                               size_t query_tokens) {
    for (const auto& entry : file.entries)
        if (entry.tiers == tiers && entry.k == k && entry.query_tokens == query_tokens)
            return &entry;
    return nullptr;
}

const tuned_setting& pick_setting(const tuning_entry& entry, double target) {
    const tuned_setting* best = nullptr;
    for (const auto& setting : entry.settings)
        if (setting.target >= target - 1e-9 && (!best || setting.qps > best->qps))
            best = &setting;
    if (!best) {
        std::string list;
        for (const auto& setting : entry.settings)
            list += fmt::format("{}{:g}", list.empty() ? "" : ", ", setting.target);
        throw std::invalid_argument(fmt::format(
            "no tuned setting reaches target {target:g} for tiers {tiers} and k {k} (tuned: {list})",
            "target"_a = target,
            "tiers"_a = entry.tiers,
            "k"_a = entry.k,
            "list"_a = list.empty() ? "none" : list));
    }
    return *best;
}
}  // namespace mars::search
