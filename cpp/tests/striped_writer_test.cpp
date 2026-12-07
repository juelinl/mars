// io::write_striped against the round-robin stripe layout built here: shard s holds units s, s + n,
// ... back to back, and the sidecar names the absolute shard paths. Covers one-file mode, a tail
// that is not a page multiple, read-back through io::striped_handle and refusal to overwrite
// shards. Also io::bulk_read of aligned and unaligned ranges across its 64 MiB chunks, striped or
// not, and storage::crc32c_bytes (chunked, combined) against crc32c_file, of plain and striped
// files.
#include <fcntl.h>
#include <fmt/format.h>
#include <unistd.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/print.hpp"
#include "exec/team.hpp"
#include "io/bulk_read.hpp"
#include "io/striped_file.hpp"
#include "storage/bundle.hpp"
namespace fs = std::filesystem;
using namespace mars;
using namespace fmt::literals;

namespace mars::test {

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error(what);
}

std::string slurp(const fs::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        const fs::path dir =
            fs::temp_directory_path() / ("striped_writer_test_" + std::to_string(getpid()));
        fs::create_directories(dir);
        std::mt19937_64 rng(5);
        for (const uint64_t bytes :
             {uint64_t(5 << 20) + 12288, uint64_t(3 << 20) + 4096 + 100, uint64_t(4096)}) {
            for (const size_t shards : {size_t(0), size_t(2), size_t(3), size_t(6)}) {
                const uint64_t unit = 65536;
                io::byte_buffer data(bytes);
                for (uint64_t i = 0; i < bytes; ++i)
                    data.data()[i] = uint8_t(rng());
                const std::string tag = std::to_string(bytes) + "-" + std::to_string(shards);
                const fs::path bundle = dir / ("bundle-" + tag);
                const std::string rel = "base/flat/1bit.x.bin", path = (bundle / rel).string();
                std::vector<std::string> roots, files;
                for (size_t s = 0; s < shards; ++s) {
                    roots.push_back((dir / ("d" + std::to_string(s))).string());
                    files.push_back(io::shard_path(roots.back(), bundle.string() + "/", rel));
                    check(
                        files.back() == (fs::path(roots.back()) / ("bundle-" + tag) / rel).string(),
                        "shard path");
                }
                io::write_striped(path, data.data(), bytes, files, unit, 5, 3);
                if (!shards) {
                    check(!io::has_stripes(path) &&
                              slurp(path) ==
                                  std::string(reinterpret_cast<const char*>(data.data()), bytes),
                          "one-file write differs");
                    continue;
                }
                // The expected shards: unit u goes to shard u mod n, in order.
                std::vector<std::string> expected(shards);
                for (uint64_t u = 0, at = 0; at < bytes; ++u, at += unit)
                    expected[u % shards].append(reinterpret_cast<const char*>(data.data()) + at,
                                                size_t(std::min(unit, bytes - at)));
                for (size_t s = 0; s < shards; ++s)
                    check(slurp(files[s]) == expected[s],
                          "shard " + std::to_string(s) + " differs (" + tag + ")");
                std::string side = "stripe 65536\n";
                for (const auto& f : files)
                    side += fs::absolute(f).lexically_normal().string() + "\n";
                check(slurp(path + ".stripes") == side, "sidecar differs (" + tag + ")");
                io::striped_handle h(path, O_RDONLY);
                check(h.size() == bytes, "striped size");
                std::vector<uint8_t> back(bytes);
                io::pread_striped(h.view(), back.data(), bytes, 0);
                check(!std::memcmp(back.data(), data.data(), bytes),
                      "striped read-back differs (" + tag + ")");
                // verify_bundle hashes a striped tier file through its stripes.
                check(storage::crc32c_file(path) == storage::crc32c_bytes(data.data(), bytes),
                      "crc32c_file of a striped file differs (" + tag + ")");
                bool threw = false;
                try {
                    io::write_striped(path, data.data(), bytes, files, unit);
                } catch (const std::exception&) {
                    threw = true;
                }
                check(threw, "overwrote existing shards");
            }
        }
        // bulk_read: ranges at page-aligned and unaligned offsets and destinations, one file and
        // striped, spanning more than one 64 MiB chunk.
        for (const size_t shards : {size_t(0), size_t(3)}) {
            const uint64_t bytes = (uint64_t(130) << 20) + 12288 + 5, unit = 65536;
            io::byte_buffer data(bytes);
            for (uint64_t i = 0; i < bytes; i += 8) {
                const uint64_t r = rng();
                std::memcpy(data.data() + i, &r, size_t(std::min<uint64_t>(8, bytes - i)));
            }
            const fs::path bundle = dir / ("bulk-" + std::to_string(shards));
            const std::string path = (bundle / "base/residual/8bit.x.bin").string();
            std::vector<std::string> files;
            for (size_t s = 0; s < shards; ++s)
                files.push_back(io::shard_path((dir / ("b" + std::to_string(s))).string(),
                                               bundle.string() + "/",
                                               "base/residual/8bit.x.bin"));
            fs::create_directories(bundle / "base/residual");
            io::write_striped(path, data.data(), bytes, files, unit);
            const std::vector<std::pair<uint64_t, uint64_t>> ranges = {
                {0, bytes},
                {12288, bytes - 12288 - 4093},
                {100, bytes - 200},
                {unit * 3 - 7, unit + 9}};
            for (const auto& [offset, length] : ranges)
                // A page-aligned destination, and one 3 bytes past it.
                for (const size_t shift : {size_t(0), size_t(3)}) {
                    io::byte_buffer back(length + shift);
                    io::bulk_read(path, offset, back.data() + shift, length, mars::exec::team(4));
                    check(!std::memcmp(back.data() + shift, data.data() + offset, length),
                          "bulk_read differs at offset " + std::to_string(offset) + " (" +
                              std::to_string(shards) + " shards)");
                }
        }
        // CRC32C: the chunked and combined checksum equals the file's, across chunk boundaries and
        // at odd lengths.
        for (const uint64_t bytes :
             {uint64_t(0), uint64_t(7), uint64_t(64 << 20), uint64_t(130 << 20) + 13}) {
            io::byte_buffer data(bytes ? bytes : 1);
            for (uint64_t i = 0; i < bytes; ++i)
                data.data()[i] = uint8_t(rng() >> 7);
            const fs::path p = dir / ("crc-" + std::to_string(bytes));
            std::ofstream(p, std::ios::binary)
                .write(reinterpret_cast<const char*>(data.data()), std::streamsize(bytes));
            check(storage::crc32c_bytes(data.data(), bytes) == storage::crc32c_file(p.string()),
                  "crc32c_bytes differs from crc32c_file at " + std::to_string(bytes) + " bytes");
        }
        fs::remove_all(dir);
        mars::print_line(
            "striped writer: round-robin shards, sidecars, read-back, bulk_read and CRC32C agree");
        return 0;
    } catch (const std::exception& e) {
        mars::print_stderr("striped_writer_test: {error}", "error"_a = e.what());
        return 1;
    }
}
