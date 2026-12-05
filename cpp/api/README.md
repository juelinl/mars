# api

The public C++ API's implementation: `include/mars/` declares it, this module defines it over the
library's modules. `index.cpp` opens an index (`search::searcher` with its worker pool) and runs
batches; `build.cpp` builds one; `guard.hpp` turns internal exceptions into the public ones
(`mars/errors.hpp`); `cpu.cpp` checks the CPU, compiled for baseline x86-64 so it runs anywhere.

Depends on: every library module. Only `apps` and `tests` include it.
