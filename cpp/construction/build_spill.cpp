// Where a build writes, and its spills (construction/build_spill.hpp).
#include "construction/build_spill.hpp"
#include <fcntl.h>
#include <omp.h>
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include "exec/team.hpp"

namespace fs = std::filesystem;

namespace mars::construction {
namespace {
// Removes a spill directory once nothing else is in it.
void remove_empty_dir(const fs::path& dir) {
    std::error_code ec;
    if (fs::is_directory(dir, ec) && fs::is_empty(dir, ec))
        fs::remove(dir, ec);
}
}  // namespace

build_place::build_place(const std::string& out_dir,
                         std::vector<std::string> shard_roots,
                         uint64_t unit)
    : out(out_dir),
      roots(std::move(shard_roots)),
      stripe_unit(unit),
      write_threads(std::max<size_t>(8, 4 * roots.size())) {}

std::string build_place::path(const std::string& relative) const {
    return (out / relative).string();
}

std::vector<std::string> build_place::shards(const std::string& relative) const {
    std::vector<std::string> paths;
    for (const auto& root : roots)
        paths.push_back(io::shard_path(root, out.string(), relative));
    return paths;
}

void build_place::remove(const std::string& relative) const {
    const auto parts = shards(relative);
    for (const auto& part : parts)
        fs::remove(part);
    fs::remove(path(relative));
    fs::remove(path(relative) + ".stripes");
    remove_empty_dir(fs::path(path(relative)).parent_path());
    for (const auto& part : parts)
        remove_empty_dir(fs::path(part).parent_path());
}

residual_spill::residual_spill(const build_place& place, size_t record_bytes, size_t chunk_rows)
    : path_(place.path(relative)),
      shards_(place.shards(relative)),
      record_bytes_(record_bytes),
      chunk_rows_(chunk_rows) {
    writer_ = std::make_unique<io::striped_writer>(
        path_, shards_, place.stripe_unit, place.write_threads);
    const size_t chunk_bytes = chunk_rows * record_bytes;
    if (chunk_bytes % writer_->piece())
        throw std::invalid_argument("mars_build: residual spill chunks must be whole stripe units");
    for (auto& buf : buffers_)
        buf = io::byte_buffer(chunk_bytes);
}

uint8_t* residual_spill::buffer(size_t first) {
    const size_t slot = (first / chunk_rows_) % 2;
    if (pending_[slot].valid())
        pending_[slot].get();
    return buffers_[slot].data();
}

void residual_spill::write(size_t first, size_t count) {
    const size_t slot = (first / chunk_rows_) % 2;
    uint8_t* records = buffers_[slot].data();
    // The file is whole pages, so the last chunk's tail is zeros.
    const uint64_t bytes = count * record_bytes_, padded = (bytes + 4095) / 4096 * 4096;
    std::memset(records + bytes, 0, padded - bytes);
    io::striped_writer* writer = writer_.get();
    pending_[slot] =
        std::async(std::launch::async, [writer, records, padded, at = first * record_bytes_] {
            writer->write(at, records, padded);
        });
}

void residual_spill::finish() {
    for (auto& part : pending_)
        if (part.valid())
            part.get();
    writer_->finish();
    writer_.reset();
    for (auto& buf : buffers_)
        buf = io::byte_buffer();
    reader_ = std::make_unique<io::striped_handle>(path_, O_RDONLY | O_DIRECT);
}

void residual_spill::read(size_t first_token, size_t tokens, uint8_t* dst) const {
    const uint64_t b0 = uint64_t(first_token) * record_bytes_,
                   b1 = b0 + uint64_t(tokens) * record_bytes_;
    const uint64_t a0 = b0 / 4096 * 4096, a1 = (b1 + 4095) / 4096 * 4096;
    thread_local io::byte_buffer bounce;
    if (bounce.size() < a1 - a0)
        bounce = io::byte_buffer(std::max<uint64_t>(a1 - a0, uint64_t(1) << 20));
    io::pread_striped(reader_->view(), bounce.data(), a1 - a0, a0);
    std::memcpy(dst, bounce.data() + (b0 - a0), b1 - b0);
}

sample_spill::sample_spill(const build_place& place, size_t dim, size_t expected, size_t sub)
    : place_(place),
      dim_(dim),
      expected_(expected),
      sub_(sub),
      path_(place.path(relative)),
      sorted_path_(place.path(sorted_relative)),
      shards_(place.shards(relative)),
      sorted_shards_(place.shards(sorted_relative)) {
    subset_.resize(sub_ * dim_);
    writer_ = std::make_unique<io::striped_writer>(
        path_, shards_, place.stripe_unit, place.write_threads);
    const size_t block_bytes = kBlockRows * row_bytes();
    if ((block_bytes / 2) % writer_->piece())
        throw std::invalid_argument("mars_build: sample spill buffers must be whole stripe units");
    for (auto& buf : buffers_)
        buf = io::byte_buffer(block_bytes / 2);
}

// The subset index of sample row j, or SIZE_MAX if the coarse subset (rows i * expected / sub)
// does not hold it.
size_t sample_spill::subset_index(size_t j) const {
    const size_t i = (j * sub_ + expected_ - 1) / expected_;
    return i < sub_ && i * expected_ / sub_ == j ? i : SIZE_MAX;
}

// Writes the current buffer in the background, a partial one zero padded to whole pages.
void sample_spill::flush() {
    const uint64_t bytes = fill_ * row_bytes(), padded = (bytes + 4095) / 4096 * 4096;
    uint8_t* data = buffers_[slot_].data();
    std::memset(data + bytes, 0, padded - bytes);
    io::striped_writer* w = writer_.get();
    pending_[slot_] = std::async(std::launch::async,
                                 [w, data, padded, at = written_] { w->write(at, data, padded); });
    written_ += bytes;
    slot_ ^= 1;
    fill_ = 0;
    if (pending_[slot_].valid())
        pending_[slot_].get();
}

void sample_spill::append(const float* rows, const uint32_t* at, size_t count) {
    for (size_t j = 0; j < count;) {
        const size_t take = std::min(buffer_rows() - fill_, count - j);
        float* dst = reinterpret_cast<float*>(buffers_[slot_].data()) + fill_ * dim_;
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < take; ++q) {
            const float* src = rows + size_t(at[j + q]) * dim_;
            std::memcpy(dst + q * dim_, src, dim_ * 4);
            const size_t i = subset_index(total_ + q);
            if (i != SIZE_MAX)
                std::memcpy(subset_.data() + i * dim_, src, dim_ * 4);
        }
        fill_ += take;
        total_ += take;
        j += take;
        if (fill_ == buffer_rows())
            flush();
    }
}

void sample_spill::finish() {
    if (total_ != expected_)
        throw std::logic_error("sample spill: row count");
    if (fill_)
        flush();
    for (auto& part : pending_)
        if (part.valid())
            part.get();
    writer_->finish();
    writer_.reset();
    for (auto& buf : buffers_)
        buf = io::byte_buffer();
}

// scan reads the sample file in blocks with the next read in flight. parents_known reads each
// block again, sorts its rows by parent (a stable counting sort) and writes them to the sorted file
// at the same offset, one block in flight each way. parent_rows reads the parent's run from every
// sorted block.
hkm_sample sample_spill::sample() {
    hkm_sample sample;
    sample.num_rows = total_;
    const size_t dim = dim_, rb = row_bytes(), B = kBlockRows, total = total_;
    const size_t blocks = (total + B - 1) / B;
    auto block_count = [total, B](size_t k) {
        return std::min(B, total - k * B);
    };
    auto block_bytes = [total, B, rb](size_t k) {  // the file is whole pages
        return (std::min(B, total - k * B) * rb + 4095) / 4096 * 4096;
    };
    // Reads every block of `path` in order with the next in flight: f(k, rows).
    auto blocks_of = [=](const std::string& path,
                         const std::function<void(size_t, uint8_t*)>& part) {
        io::byte_buffer buf[2] = {io::byte_buffer(B * rb), io::byte_buffer(B * rb)};
        const exec::team readers(16);  // one block in flight at a time
        auto read = [&](size_t k) {
            io::bulk_read(path, k * B * rb, buf[k % 2].data(), block_bytes(k), readers);
        };
        auto next = std::async(std::launch::async, read, size_t(0));
        for (size_t k = 0; k < blocks; ++k) {
            next.get();
            if (k + 1 < blocks)
                next = std::async(std::launch::async, read, k + 1);
            part(k, buf[k % 2].data());
        }
    };
    sample.coarse_subset = [this, dim](size_t sub, float* dst) {
        if (sub != sub_)
            throw std::logic_error("sample spill: subset size");
        std::memcpy(dst, subset_.data(), sub * dim * 4);
        std::vector<float>().swap(subset_);
    };
    sample.scan = [=, this](const hkm_sample::block_fn& part) {
        blocks_of(path_, [&](size_t k, uint8_t* rows) {
            part(k * B, block_count(k), reinterpret_cast<const float*>(rows));
        });
    };
    sample.parents_known = [=, this](const std::vector<uint32_t>& labels,
                                     const std::vector<size_t>& start) {
        const size_t P = start.size() - 1;
        parents_ = P;
        run_start_.assign(blocks * (P + 1), 0);
        io::striped_writer writer(
            sorted_path_, sorted_shards_, place_.stripe_unit, place_.write_threads);
        io::byte_buffer out[2] = {io::byte_buffer(B * rb), io::byte_buffer(B * rb)};
        std::future<void> pending;
        blocks_of(path_, [&](size_t k, uint8_t* rows) {
            const size_t count = block_count(k);
            uint32_t* run = run_start_.data() + k * (P + 1);
            for (size_t i = 0; i < count; ++i)
                ++run[labels[k * B + i] + 1];
            for (size_t p = 0; p < P; ++p)
                run[p + 1] += run[p];
            std::vector<uint32_t> cursor(run, run + P);
            uint8_t* to = out[k % 2].data();
            if (pending.valid())
                pending.get();  // block k - 1's write, which uses the other buffer
            for (size_t i = 0; i < count; ++i)
                std::memcpy(to + size_t(cursor[labels[k * B + i]]++) * rb, rows + i * rb, rb);
            const uint64_t bytes = block_bytes(k);
            std::memset(to + count * rb, 0, bytes - count * rb);
            pending = std::async(std::launch::async, [&writer, to, bytes, at = k * B * rb] {
                writer.write(at, to, bytes);
            });
        });
        if (pending.valid())
            pending.get();
        writer.finish();
        sorted_ = std::make_unique<io::striped_handle>(sorted_path_, O_RDONLY | O_DIRECT);
    };
    sample.parent_rows = [=, this](size_t p, const uint32_t*, size_t count, float* dst) {
        const io::striped_file& view = sorted_->view();
        thread_local io::byte_buffer bounce;
        size_t done = 0;
        for (size_t k = 0; k < blocks; ++k) {
            const uint32_t* run = run_start_.data() + k * (parents_ + 1);
            const size_t len = run[p + 1] - run[p];
            if (!len)
                continue;
            const uint64_t b0 = (k * B + run[p]) * rb, b1 = b0 + len * rb;
            const uint64_t a0 = b0 / 4096 * 4096, a1 = (b1 + 4095) / 4096 * 4096;
            if (bounce.size() < a1 - a0)
                bounce = io::byte_buffer(std::max<uint64_t>(a1 - a0, uint64_t(1) << 20));
            io::pread_striped(view, bounce.data(), a1 - a0, a0);
            std::memcpy(
                reinterpret_cast<uint8_t*>(dst) + done * rb, bounce.data() + (b0 - a0), len * rb);
            done += len;
        }
        if (done != count)
            throw std::logic_error("sample spill: parent rows");
    };
    return sample;
}
}  // namespace mars::construction
