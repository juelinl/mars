# Notes for agents and contributors

The user documentation in [`docs/`](../docs/README.md) is kept short. These pages hold the details behind it: read
them before changing the engine, its formats or its defaults. Documentation lives only here and in `docs/`, never in
the code folders; pages refer to the code by path.

| Page | What it covers |
|---|---|
| [architecture.md](architecture.md) | modules and layering, a query's path through the code, kernel dispatch, I/O, tests and checks |
| [modules.md](modules.md) | what each module under `cpp/` holds and may depend on, with the files to read |
| [design.md](design.md) | why each default is what it is, with the measurements behind it |
| [formats.md](formats.md) | every on-disk file: the bundle manifest, tier files, orders, `tuning.json`, plan files |
| [building.md](building.md) | what `mars_build` does stage by stage, its configuration, time and memory, striping |
| [searching.md](searching.md) | every `mars_search` option, the fixed rules, closed and open loop, output fields, profiles |
| [tuning.md](tuning.md) | choosing a placement, how `mars_tune` searches, the margin rule, gamma, a worked example |
| [concepts.md](concepts.md) | the longer explanation of the stages, tiers, placements and page layout |
| [data.md](data.md) | input formats in full, ground truth, corpus and index sizes from the paper |
| [faq.md](faq.md) | the full troubleshooting list |
| [cli.md](cli.md) | the full option reference of the four programs |
| [getting-started.md](getting-started.md) | the longer walkthrough, with requirements in detail |
| [third-party.md](third-party.md) | the vendored libraries: versions, licenses, what is kept, how to update |

Verification rule for engine changes: a rebuilt index must be byte-identical and searches must return identical ids
(see architecture.md, "Tests and checks"); `./check.sh` runs the build, the tests, the format check and the layering
check.
