// describe_index, verify_index and estimate_memory (include/mars/inspect.hpp) over
// storage::bundle.
#include "mars/inspect.hpp"
#include "api/guard.hpp"
#include "storage/bundle.hpp"

namespace mars {
index_contents describe_index(const std::string& path) {
    return api::guarded([&] {
        const storage::bundle bundle(path);
        index_contents contents;
        contents.id = bundle.id();
        contents.dim = bundle.dim();
        contents.num_documents = bundle.documents();
        contents.num_tokens = bundle.tokens();
        contents.num_leaves = bundle.partitions();
        for (const auto& file : bundle.files())
            contents.files.push_back(
                {file.path, file.kind, file.layout, file.bits, file.bytes, file.hash});
        for (const char* tier : {"router_leaves", "ivf", "flat", "residual_hi", "residual_lo"})
            if (!bundle.tier_file(tier).empty())
                contents.tiers.emplace_back(tier, bundle.tier_layout(tier));
        return contents;
    });
}

void verify_index(const std::string& path, bool require_hashes) {
    api::guarded([&] { storage::verify_bundle(path, require_hashes); });
}

memory_estimate estimate_memory(const std::string& path) {
    return api::guarded([&] {
        const storage::bundle bundle(path);
        auto bytes_of = [&](const std::string& file) -> uint64_t {
            if (file.empty())
                return 0;
            for (const auto& entry : bundle.files())
                if (bundle.file(entry.path) == file)
                    return entry.bytes;
            return 0;
        };
        memory_estimate estimate;
        estimate.ivf = bytes_of(bundle.tier_file("ivf"));
        estimate.flat = bytes_of(bundle.tier_file("flat"));
        estimate.residual =
            bytes_of(bundle.tier_file("residual_hi")) + bytes_of(bundle.tier_file("residual_lo"));
        estimate.always = bytes_of(bundle.tier_file("router_leaves")) +
                          bytes_of(bundle.file("documents.bin")) +
                          bytes_of(bundle.file("rotation.bin"));
        return estimate;
    });
}
}  // namespace mars
