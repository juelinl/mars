// What a search runs with (search/config.hpp).
#include "search/config.hpp"
#include <algorithm>

namespace mars::search {
const char* placement_name(placement p) {
    return p == placement::kDram ? "ram" : "ssd";
}

query_settings setting(size_t k, size_t nprobe, size_t k_doc, double c_shortlist) {
    query_settings s;
    s.k = k;
    s.nprobe = nprobe;
    s.k_doc = k_doc;
    s.shortlist = std::min(s.shortlist, k_doc);
    s.c_shortlist = c_shortlist;
    return s;
}
}  // namespace mars::search
