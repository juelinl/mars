#pragma once
// Builds the IVF lookup tier (storage/ivf_lookup.hpp): for every token, the padded position of its
// entry in the persisted IVF, with the clusters in bucket-id order. A build derives it from the
// index's inverted lists; an existing bundle can derive it from its IVF and flat tiers alone.
#include <cstdint>
#include <string>
#include <vector>
#include "search/index.hpp"

namespace mars::construction {
// Where the lookup file goes in a bundle, and its manifest entry.
inline constexpr const char* ivf_lookup_path = "base/ivf/lookup.bucket-order.bin";
inline constexpr const char* ivf_lookup_layout = "bucket-order";
// Writes the lookup of a full index (codes, factors, inverted lists). Position p of bucket c holds
// token inv_list[cluster_pos[c] + p]; a token spilled into several lists maps to its first entry.
void write_ivf_lookup_from_lists(const mvr_index& index, const std::string& output);

// What add_ivf_lookup or check_ivf_lookup did: counts, file size and the seconds of each step.
struct ivf_lookup_report {
    uint64_t tokens = 0, documents = 0, spare_entries = 0, file_bytes = 0;
    uint64_t checked_documents = 0;  // gathered records compared byte for byte with the flat file
    double load_s = 0, derive_s = 0, write_s = 0, check_s = 0;
    std::string json() const;
};

// Derives the lookup of `bundle_dir` from its IVF and flat tiers, writes it there and registers
// tier ivf_lookup in the manifest; a bundle that already has one is refused. IVF entries are
// grouped by document id and matched to the tokens of the document's flat record by exact equality
// of code bytes and factor. Tokens of one document with identical codes and factors are
// interchangeable (same scores, same sign bits), so they pair up in sorted order. Every token must
// match exactly one entry. Entries left over must be copies of matched ones (IVF spilling), and
// there must be exactly as many as IVF entries minus document tokens. With `check`, the result is
// then verified as check_ivf_lookup does.
ivf_lookup_report add_ivf_lookup(const std::string& bundle_dir, bool check = true);
// Gathers every document's record from the IVF through the bundle's ivf_lookup tier and compares
// it with the flat file's record byte for byte; throws on a mismatch.
ivf_lookup_report check_ivf_lookup(const std::string& bundle_dir);
}  // namespace mars::construction
