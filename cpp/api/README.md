# api

The public C++ API's implementation: `include/mars/` declares it, this module defines it over the
library's modules. `index.cpp` opens an index (`search::searcher` with its worker pool) and runs
batches; `build.cpp` builds one; `guard.hpp` turns internal exceptions into the public ones
(`mars/errors.hpp`); `cpu.cpp` checks the CPU, compiled for baseline x86-64 so it runs anywhere.
`engine.hpp` is an opened index with its threads, the one load path behind `mars::index`, `mars_search` and
`mars_tune`; `tuner.hpp` finds the fastest setting per recall target (`index::tune`, `mars_tune`), and
`calibration.hpp` fits gamma.

Depends on: every library module. Only `apps` and `tests` include it.
