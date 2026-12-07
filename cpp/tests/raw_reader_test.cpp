// construction::raw_file reads token embeddings from a .npy file (float16 or float32, header format
// 1.0 or 2.0) exactly as from the earlier raw format (int32 count, int32 dimension, then the rows).
// Every row of every file reads back as the same float32 values, in chunks that cross row and
// 4 KiB boundaries, and malformed files are refused.
#include "construction/raw_reader.hpp"
#include <fmt/format.h>
#include <immintrin.h>
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/print.hpp"
using namespace mars;
using namespace fmt::literals;
namespace fs = std::filesystem;

namespace mars::test {

namespace {
void check(bool ok, const std::string& what) {
    if (!ok)
        throw std::runtime_error("FAILED: " + what);
}

void fails(const std::function<void()>& f, const std::string& what) {
    try {
        f();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("FAILED (no error): " + what);
}

void write_bytes(const std::string& path, const std::string& head, const void* data, size_t bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(head.data(), std::streamsize(head.size()));
    out.write(static_cast<const char*>(data), std::streamsize(bytes));
    if (!out)
        throw std::runtime_error("cannot write " + path);
}

// A .npy header for a C-order (rows, cols) array of `descr`, padded with spaces to a multiple of 64
// bytes and ending in a newline, as numpy.lib.format writes it.
std::string npy_header(const std::string& descr, size_t rows, size_t cols, int major) {
    std::string dict = "{'descr': '" + descr + "', 'fortran_order': False, 'shape': (" +
                       std::to_string(rows) + ", " + std::to_string(cols) + "), }";
    const size_t prefix = major == 1 ? 10 : 12;
    while ((prefix + dict.size() + 1) % 64)
        dict += ' ';
    dict += '\n';
    std::string head = "\x93NUMPY";
    head += char(major);
    head += char(0);
    const uint32_t length = uint32_t(dict.size());
    head += char(length & 0xff);
    head += char((length >> 8) & 0xff);
    if (major != 1) {
        head += char((length >> 16) & 0xff);
        head += char((length >> 24) & 0xff);
    }
    return head + dict;
}

uint16_t to_half(float f) {
    return uint16_t(_cvtss_sh(f, 0));
}
}  // namespace

}  // namespace mars::test

int main() {
    using namespace mars::test;
    try {
        const fs::path dir =
            fs::temp_directory_path() / ("raw_reader_test_" + std::to_string(getpid()));
        fs::create_directories(dir);
        // 1,001 rows of 72 values: rows are not a whole number of 4 KiB pages, so reads start and end
        // inside pages. Values are exact in float16, so every file holds the same numbers.
        const size_t rows = 1001, cols = 72;
        std::mt19937 rng(7);
        std::uniform_int_distribution<int> q(-2048, 2048);
        std::vector<float> f32(rows * cols);
        std::vector<uint16_t> f16(rows * cols);
        for (size_t i = 0; i < f32.size(); ++i) {
            f32[i] = float(q(rng)) / 1024.0f;
            f16[i] = to_half(f32[i]);
        }
        std::string legacy(8, '\0');
        const int32_t n32 = int32_t(rows), d32 = int32_t(cols);
        std::memcpy(legacy.data(), &n32, 4);
        std::memcpy(legacy.data() + 4, &d32, 4);
        const struct {
            const char* name;
            std::string head;
            const void* data;
            size_t bytes;
            bool half;
        } files[] = {
            {"legacy.f32.bin", legacy, f32.data(), f32.size() * 4, false},
            {"legacy.f16.bin", legacy, f16.data(), f16.size() * 2, true},
            {"v1.f4.npy", npy_header("<f4", rows, cols, 1), f32.data(), f32.size() * 4, false},
            {"v1.f2.npy", npy_header("<f2", rows, cols, 1), f16.data(), f16.size() * 2, true},
            {"v2.f2.npy", npy_header("<f2", rows, cols, 2), f16.data(), f16.size() * 2, true},
        };
        for (const auto& f : files) {
            const std::string path = (dir / f.name).string();
            write_bytes(path, f.head, f.data, f.bytes);
            const construction::raw_file raw(path);
            check(raw.n() == rows && raw.d() == cols, std::string(f.name) + ": shape");
            check(raw.half() == f.half, std::string(f.name) + ": value width");
            construction::raw_chunk chunk;
            for (size_t first = 0; first < rows; first += 137) {
                const size_t count = std::min<size_t>(137, rows - first);
                raw.read(first, count, chunk);
                check(!std::memcmp(chunk.rows, f32.data() + first * cols, count * cols * 4),
                      std::string(f.name) + ": rows " + std::to_string(first));
            }
        }
        // Refused: a .npy of another dtype, a Fortran-order .npy, a 1-D .npy, a size that does not
        // match the shape, and a legacy header whose size fits neither width.
        const auto refused = [&](const char* name, const std::string& head, size_t bytes) {
            const std::string path = (dir / name).string();
            write_bytes(path, head, f32.data(), bytes);
            fails([&] { construction::raw_file r(path); }, name);
        };
        refused("f8.npy", npy_header("<f8", rows, cols, 1), f32.size() * 4);
        std::string fortran = npy_header("<f4", rows, cols, 1);
        fortran.replace(fortran.find("False"), 5, "True ");
        refused("fortran.npy", fortran, f32.size() * 4);
        std::string one_d = npy_header("<f4", rows, cols, 1);
        one_d.replace(one_d.find("(1001, 72)"), 10, "(72072,)  ");
        refused("1d.npy", one_d, f32.size() * 4);
        refused("short.npy", npy_header("<f4", rows, cols, 1), f32.size() * 4 - 4);
        refused("legacy-bad.bin", legacy, f32.size() * 3);
        fs::remove_all(dir);
        print_line(
            "raw_reader: .npy (float16, float32; header 1.0 and 2.0) reads as the earlier format");
        return 0;
    } catch (const std::exception& e) {
        print_stderr("{error}", "error"_a = e.what());
        return 1;
    }
}
