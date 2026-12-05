# config

The device settings: how the SSD tiers are read (io_uring ring depths and flags, read alignment, read merging), with
their defaults and validation in one place (`settings.hpp`). `mars_search` builds them from a device profile (`MARS_*`
KEY=VALUE pairs); tests build them in code. The environment is never read. Everything else a search is loaded with is
`search::engine_config` (`search/config.hpp`).

Depends on: nothing in MARS.
