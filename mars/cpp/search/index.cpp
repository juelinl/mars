// Loading, building and encoding mvr_index (index.hpp).
#include "search/index.hpp"
#include "storage/persisted_ivf.hpp"

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <stdexcept>
#include <unordered_map>

#include "core/doc_format.hpp"
#include "core/quantization.hpp"
#include "core/rabitq/rabitq_impl.hpp"
#include "core/rabitq/space.hpp"

namespace mars {

using namespace mars::rabitq;

mvr_index::mvr_index(const std::string& filename, quantized_payload_mode payload_mode)
    : requested_payload_mode_(payload_mode) {
    load(filename);
    ip_func = select_excode_ipfunc(ex_bits);
}

mvr_index::mvr_index(size_t n, size_t d, size_t n_clusters, size_t ex_bits)
    : n(n), d(d), n_clusters(n_clusters), ex_bits(ex_bits) {
    rotator = choose_rotator<float>(d, RotatorType::FhtKacRotator, round_up_to_multiple(d, 64));
    padded_dim = rotator->size();

    one_bit_codes.resize(n * padded_dim / 8);
    ex_codes.resize(n * padded_dim * ex_bits / 8);
    one_bit_factors.resize(n);
    ex_factors.resize(n);

    ip_func = select_excode_ipfunc(ex_bits);

    ivf = new ivf_pg(n_clusters, d);
}

mvr_index::mvr_index(size_t d,
                     mars::rabitq::Rotator<float>* owned_rotator,
                     aligned_vector_64<char> codes,
                     std::vector<float> factors,
                     std::vector<token_id_t> inv_list,
                     std::vector<size_t> cluster_pos,
                     const std::vector<int>& doc_lens)
    : n(factors.size()),
      d(d),
      n_clusters(cluster_pos.empty() ? 0 : cluster_pos.size() - 1),
      ex_bits(4),
      padded_dim(owned_rotator->size()),
      rotator(owned_rotator),
      one_bit_codes(std::move(codes)),
      one_bit_factors(std::move(factors)),
      requested_payload_mode_(quantized_payload_mode::OneBitOnly),
      loaded_payload_mode_(quantized_payload_mode::OneBitOnly) {
    if (one_bit_codes.size() != n * padded_dim / 8 || inv_list.size() != n || !n_clusters ||
        cluster_pos.back() != n)
        throw std::invalid_argument("in-memory index: codes, factors and inverted lists disagree");
    ip_func = select_excode_ipfunc(ex_bits);
    ivf = new ivf_pg(n_clusters, d);
    ivf->inv_list = std::move(inv_list);
    ivf->cluster_pos = std::move(cluster_pos);
    set_doc_mapping(doc_lens);
}

mvr_index::~mvr_index() {
    delete rotator;
    delete ivf;
}

void mvr_index::quantize(const float* data) {
    size_t batch_size = 10240;
    for (size_t start = 0; start < n; start += batch_size) {
        size_t end = std::min(start + batch_size, n);
        size_t current_batch_size = end - start;

        std::vector<float> rotated_data(current_batch_size * padded_dim);
#pragma omp parallel for
        for (size_t i = 0; i < current_batch_size; ++i) {
            rotator->rotate(&data[(start + i) * d], &rotated_data[i * padded_dim]);

            encode_one_bit(
                &rotated_data[i * padded_dim],
                padded_dim,
                reinterpret_cast<uint64_t*>(&one_bit_codes[(start + i) * padded_dim / 8]),
                &one_bit_factors[start + i]);

            encode_ex_bits(
                &rotated_data[i * padded_dim],
                padded_dim,
                ex_bits,
                reinterpret_cast<uint8_t*>(&ex_codes[(start + i) * padded_dim * ex_bits / 8]),
                &ex_factors[start + i]);
        }
    }
}

void mvr_index::set_doc_mapping(const std::vector<int>& doc_lens) {
    num_docs = doc_lens.size();
    doc_offsets.resize(num_docs + 1);
    for (size_t i = 0; i < num_docs; ++i) {
        doc_offsets[i + 1] = doc_offsets[i] + doc_offset_t(doc_lens[i]);
    }
    // A routing-only index serves from tier files, which carry the document ids.
    if (loaded_payload_mode_ != quantized_payload_mode::RoutingOnly) {
        doc_ids.resize(n);
        for (size_t i = 0; i < num_docs; ++i) {
            for (size_t j = 0; j < doc_lens[i]; ++j) {
                doc_ids[doc_offsets[i] + j] = doc_id_t(i);
            }
        }
    }
    if (size_t(doc_offsets[num_docs]) != n) {
        throw std::runtime_error(
            "Error in set_doc_mapping: total number of vectors does not match!");
    }
}

void mvr_index::load(const std::string& filename) {
    // A bundle's rotation.bin holds the dimensions and the rotator only. Serving from a bundle
    // needs no document codes, inverted lists or graph: the persisted IVF, flat and residual
    // files and the router hold everything else.
    if (std::filesystem::path(filename).filename() == "rotation.bin") {
        if (requested_payload_mode_ != quantized_payload_mode::RoutingOnly)
            throw std::invalid_argument("rotation.bin loads only a routing-only index");
        std::ifstream inf(filename, std::ios::binary);
        const auto header = doc_format::read_header(inf, filename);
        n = header.n;
        d = header.d;
        n_clusters = header.n_clusters;
        ex_bits = header.ex_bits;
        padded_dim = header.padded_dim;
        rotator = doc_format::load_rotator(inf, header, filename);
        loaded_payload_mode_ = quantized_payload_mode::RoutingOnly;
        ip_func = select_excode_ipfunc(ex_bits);
        ivf = new ivf_pg(n_clusters, d);  // metadata only: no lists
        return;
    }
    throw std::invalid_argument(
        filename +
        ": not a bundle's rotation.bin (index directories with doc_1bit.bin "
        "and ivf.bin are no longer supported)");
}

mvr_index::operator storage::ivf_source() const {
    storage::ivf_source s;
    s.n = n;
    s.d = d;
    s.padded_dim = padded_dim;
    s.num_docs = num_docs;
    s.n_clusters = n_clusters;
    s.one_bit_code = one_bit_codes.data();
    s.one_bit_code_size = one_bit_codes.size();
    s.one_bit_factor = one_bit_factors.data();
    s.one_bit_factor_size = one_bit_factors.size();
    s.doc_ptrs = doc_offsets.data();
    s.doc_ptrs_size = doc_offsets.size();
    s.doc_ids = doc_ids.data();
    s.doc_ids_size = doc_ids.size();
    if (ivf) {
        s.has_ivf = true;
        s.inv_list = ivf->inv_list.data();
        s.inv_list_size = ivf->inv_list.size();
        s.cluster_pos = ivf->cluster_pos.data();
        s.cluster_pos_size = ivf->cluster_pos.size();
    }
    if (rotator) {
        auto* r = rotator;
        s.rotate = [r](const float* in, float* out) {
            r->rotate(in, out);
        };
    }
    return s;
}

}  // namespace mars
