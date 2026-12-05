# Third-party code

The engine vendors two libraries, unchanged, and keeps its own derived copy of the RaBitQ kernels.

| Path | What | Version | License |
|---|---|---|---|
| `liburing/` | liburing, the io_uring interface for every SSD read | 2.15 | MIT or LGPL-2.1 (`liburing/LICENSE`); `liburing/README.mars` |
| `fmt/` | {fmt}, the formatting of every printed line, JSON row and error message | 12.2.0 | MIT (`fmt/LICENSE`); `fmt/README.md` |
| `../core/rabitq/` | RaBitQ kernels: rotation, FastScan tables and accumulation, inner products, code packing; FFHT's Fast Hadamard Transform kernels | RaBitQ-Library `3f23aef`, plus ports from v0.7.0 | Apache-2.0, FFHT MIT; `../core/rabitq/NOTICE.md` lists MARS's changes |

`cpp/CMakeLists.txt` builds liburing and {fmt} as the static libraries `mars_uring_lib` and `mars_fmt_lib`; the
RaBitQ kernels are compiled into the code that includes them. MARS used Eigen 3.4 until December 2026;
the token encoder now sums in Eigen's order (`../core/ordered_sum.hpp`), so indexes built before stay byte-identical.
