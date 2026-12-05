# C++ library

The Python package and the command-line tools are built on `libmars`, whose public API is
[`include/mars/`](../include/mars/) (`#include <mars/mars.hpp>`). It is the same API as in Python.

## Install and link

```bash
cmake -S . -B build -G Ninja && cmake --build build -j
cmake --install build --prefix /opt/mars          # libmars, its headers and its CMake package
```

```cmake
find_package(mars 0.1 REQUIRED)                   # with -DCMAKE_PREFIX_PATH=/opt/mars
target_link_libraries(app PRIVATE mars::mars)
```

Your program needs neither MARS's other headers nor `-march=native`; `libmars` is compiled for the CPU it was built on.

## Use

```cpp
#include <mars/mars.hpp>

mars::build("emb.npy", "doclens.bin", "index");

mars::index index = mars::index::open("index", {.placement = mars::placement::hybrid(), .lanes = 8});
mars::search_results results = index.search(queries, num_queries, {.k = 100, .target_recall = 0.95});
// results.ids[q * results.k + i] and results.scores[...]: query q's i-th best document

mars::tuning_result tuned = index.tune(train_queries, num_train, ground_truth, ground_truth_k);
mars::memory_estimate memory = mars::estimate_memory("index");
```

Queries are `num_queries x 32 x dim` floats, one query after another; ground truth is `num_train x ground_truth_k`
document ids, best first. Errors are exceptions derived from `mars::error`; `mars::set_log_sink` receives the library's
messages, which are dropped by default. The headers document every option.

[`examples/search.cpp`](../examples/search.cpp) (`./build.sh` builds it as `example_search INDEX QUERIES [TARGET]`)
opens an index, searches a query file and prints each query's best documents.
