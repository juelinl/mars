# C++ library

Use `libmars` to build, tune, search, and inspect indexes from C++. Include `<mars/mars.hpp>` to
access the [public headers](../include/mars/).

## Build and install

Run from the source checkout on a supported Linux x86-64 machine with CMake, Ninja, and a C++20
compiler with OpenMP. The library is compiled for the build CPU.
[Hardware and toolchain requirements](getting-started.md#install).

```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
cmake --install build --prefix "$HOME/.local"
```

The install includes the shared library, public headers, and a CMake package. In your
application's CMake project, link the imported target to an existing `app` target.

```cmake
find_package(mars 0.1 CONFIG REQUIRED)
target_compile_features(app PRIVATE cxx_std_20)
target_link_libraries(app PRIVATE mars::mars)
```

If CMake cannot find the installation, pass `-DCMAKE_PREFIX_PATH="$HOME/.local"` when configuring
your application. The imported target supplies the public include directory.

## Build and search an index

Include `<mars/mars.hpp>` and build the index once during setup.

```cpp
const std::string index_dir = "my_mars_index";
mars::build("emb.npy", "doclens.bin", index_dir);
```

At application startup, open the saved directory. Reuse the open index for each batch of queries.

```cpp
auto index = mars::index::open(index_dir, {.placement = mars::placement::all_dram()});
auto results = index.search(queries, num_queries, {.k = 10});
```

The example keeps a small corpus in DRAM. Use `mars::estimate_memory(index_dir)` to
select a placement that fits your memory budget.
[Input files](command-line.md#input-files) · [Index placement](concepts.md#index-placement).

Store query data as a contiguous buffer of `num_queries × query_tokens × dim` floats, where
`search_settings::query_tokens` is 16, 32 (the default) or 64. For query `q`,
the result at rank offset `i` is `results.ids[q * results.k + i]` with score
`results.scores[q * results.k + i]`. Missing results have ID `-1` and score `-inf`.

## Search at a recall target

With an open index, tune using the exact top document IDs for the training queries. Store these
IDs in a contiguous `int64_t` buffer with `ground_truth_k` entries per query, ordered best first.
Then search with the same placement and `k`.

```cpp
auto tuned = index.tune(train_queries, num_train, ground_truth, ground_truth_k,
                        {.k = 10, .targets = {0.95}});
if (tuned.settings.front().reachable) {
    auto results = index.search(queries, num_queries, {.k = 10, .target_recall = 0.95});
    // Use results.ids and results.scores.
}
```

Catch `mars::error` for library failures. Register a callback with `mars::set_log_sink` before
using MARS to receive build and load messages.
[Search and tuning declarations](../include/mars/index.hpp) · [Logging declarations](../include/mars/log.hpp).

## Run the bundled example

```bash
build/example_search index queries.bin
```

The example opens a hybrid index with eight lanes and returns ten results per query. It requires
at least eight available worker threads and a system that supports SSD-backed search. To supply
a recall target as the third argument, tune for hybrid placement and `k=10` first.
[Example source](../examples/search.cpp) · [Query file format](command-line.md#input-files).
