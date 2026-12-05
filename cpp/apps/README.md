# apps

The programs (`.agents/cli.md`): `mars_build` builds an index, `mars_search` searches it, `mars_tune` finds the fastest
setting per recall target and fits gamma (writing `INDEX/tuning.json`), and `mars_bundle` verifies an index or prints
its files. `mars_build` and `mars_bundle` use only the public API (`include/mars/`). `mars_search` and `mars_tune` are the
benchmark harness: `engine.hpp` opens an index through the library's `api::engine` and prints the load lines,
`search_options.hpp` is the command line, and `mars_tune` runs the library's tuner (`api/tuner.hpp`) and prints its
result table.

Depends on: every library module.
