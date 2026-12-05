# apps

The programs (`.agents/cli.md`): `mars_build` builds an index, `mars_search` searches it, `mars_tune` finds the fastest
setting per recall target and fits gamma (writing `INDEX/tuning.json`), and `mars_bundle` verifies an index or prints
its files. `engine.hpp` is the load-and-run setup `mars_search` and `mars_tune` share; `search_options.hpp` the
command line; `calibration.hpp` the gamma fit (the tuning file is `search/tuning.hpp`).

Depends on: every library module.
