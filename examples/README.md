# examples

Programs that use MARS through its public C++ API (`include/mars/`) and nothing else, as your own
code would. `./build.sh` builds them next to the tools.

- `search.cpp` (`example_search INDEX QUERIES [TARGET]`): opens an index in the hybrid placement,
  searches a query file at a recall target or at the default knobs, and prints the best documents.
