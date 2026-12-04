# {fmt} 12.2.0

Vendored from https://github.com/fmtlib/fmt, tag 12.2.0 (commit
1be298e1bd68957e4cd352e1f676f00e07dcfb57), unchanged. Only these files are kept:
`include/fmt/*.h`, `src/format.cc` and `LICENSE`.

cpp/CMakeLists.txt builds `src/format.cc` as the static library `mars_fmt_lib`, with `include/`
as a system include directory. MARS formats its printed lines, JSON rows and error messages with
it (`fmt/format.h`, and `fmt/ranges.h` for `fmt::join`); `core/print.hpp` writes the lines.

License: MIT (`LICENSE`).

To update: copy the same files from a release tag and rebuild.
