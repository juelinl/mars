// An index's shape (corpus_shape.hpp).
#include "search/corpus_shape.hpp"
#include <stdexcept>

namespace mars {
void corpus_shape::set_document_lengths(const std::vector<int>& lengths) {
    num_docs = lengths.size();
    document_offsets.assign(num_docs + 1, 0);
    for (size_t doc = 0; doc < num_docs; ++doc)
        document_offsets[doc + 1] = document_offsets[doc] + doc_offset_t(lengths[doc]);
    if (size_t(document_offsets[num_docs]) != num_tokens)
        throw std::runtime_error("the document lengths do not add up to the index's token count");
}
}  // namespace mars
