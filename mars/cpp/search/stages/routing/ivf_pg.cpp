// proximity_graph, its placeholder external_graph, and ivf_pg (ivf_pg.hpp).
#include "search/stages/routing/ivf_pg.hpp"

#include <omp.h>
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

namespace mars {

proximity_graph::proximity_graph(size_t n, size_t d) : n(n), d(d) {}

void external_graph::search(const float*, size_t, std::vector<size_t>&) {
    throw std::logic_error("explicit external router required");
}

ivf_pg::ivf_pg(size_t n_clusters, size_t d)
    : n_clusters(n_clusters), d(d), pg_index(new external_graph(n_clusters, d)) {}

ivf_pg::~ivf_pg() {
    delete pg_index;
}

}  // namespace mars
