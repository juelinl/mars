#!/usr/bin/env python3
"""Check that project includes respect the module dependency rules.

    python3 tools/check_layering.py            # exit 1 on any violation
    python3 tools/check_layering.py --list     # print the module include graph

Modules are the top-level directories under cpp/. A file in module A may
include "B/..." only if B is in ALLOWED[A]. Includes of files in the same
directory and of vendored code (<Eigen/...>) are not checked. Only config,
apps and tests may call current_settings / override_settings /
reload_settings: library code gets typed settings from its owner. Only apps
and tests may include core/print.hpp: the library prints nothing and logs
through core/log.hpp. The public headers (include/mars/) include only each
other and the standard library, and the examples (examples/) include only
<mars/...> and the standard library, and so do the Python bindings (python/src/).
See .agents/architecture.md and .agents/modules.md.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CPP = ROOT / "cpp"
PUBLIC = ROOT / "include" / "mars"

ALLOWED = {
    "core": set(),
    "exec": set(),
    "config": set(),
    "trace": set(),
    "kernels": {"core"},
    "io": {"core", "exec", "config"},
    "storage": {"core", "exec", "io", "config"},
    "search": {"core", "exec", "io", "storage", "kernels", "trace", "config"},
    "construction": {"core", "exec", "io", "storage", "kernels", "search", "trace", "config"},
    "api": {"core", "exec", "io", "storage", "kernels", "search", "construction", "trace", "config"},
    "apps": {"core", "exec", "io", "storage", "kernels", "search", "construction", "trace", "config", "api"},
    "tests": {"core", "exec", "io", "storage", "kernels", "search", "construction", "apps", "trace", "config", "api"},
}
MODULES = set(ALLOWED)
INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)
# The process-wide settings: library code receives typed settings from its
# owner instead; only these modules read or replace the global copy.
GLOBAL_SETTINGS = re.compile(r"\b(current_settings|override_settings|reload_settings)\s*\(")
GLOBAL_SETTINGS_ALLOWED = {"config", "apps", "tests"}
SOURCES = ("*.cpp", "*.hpp", "*.h")
# Printing: only the programs and tests print; the library logs (core/log.hpp).
PRINT_HEADER = "core/print.hpp"
PRINT_ALLOWED = {"apps", "tests"}


def module_of_parts(parts) -> str | None:
    """The module of a path under cpp/ given as parts."""
    return parts[0] if len(parts) > 1 and parts[0] in MODULES else None


def module_of(path: Path) -> str | None:
    return module_of_parts(path.relative_to(CPP).parts)


def edges():
    """(including file, including module, included module, include text)."""
    for pattern in SOURCES:
        for path in CPP.rglob(pattern):
            src = module_of(path)
            if src is None:
                continue
            for target in INCLUDE.findall(path.read_text(errors="replace")):
                if (path.parent / target).is_file():
                    continue  # same-directory include
                dst = module_of_parts(tuple(target.split("/")))
                if dst is not None and dst != src:
                    yield path.relative_to(ROOT), src, dst, target


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print module-to-module include counts")
    args = ap.parse_args(argv)
    graph = defaultdict(int)
    violations = []
    for path, src, dst, target in edges():
        graph[(src, dst)] += 1
        if dst not in ALLOWED[src]:
            violations.append(f"{path}: {src} -> {dst} ({target})")
    for pattern in SOURCES:
        for path in CPP.rglob(pattern):
            src = module_of(path)
            if src is None or src in GLOBAL_SETTINGS_ALLOWED:
                continue
            for line_no, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
                code = line.split("//", 1)[0]
                if GLOBAL_SETTINGS.search(code):
                    violations.append(f"{path.relative_to(ROOT)}:{line_no}: {src} reads the process-wide settings")
    for pattern in SOURCES:
        for path in CPP.rglob(pattern):
            src = module_of(path)
            if src is None or src in PRINT_ALLOWED or path.relative_to(CPP).as_posix() == PRINT_HEADER:
                continue
            if PRINT_HEADER in INCLUDE.findall(path.read_text(errors="replace")):
                violations.append(f"{path.relative_to(ROOT)}: {src} includes {PRINT_HEADER} (log through core/log.hpp)")
    for path in sorted(PUBLIC.glob("*.hpp")):
        for target in INCLUDE.findall(path.read_text(errors="replace")):
            if not target.startswith("mars/"):
                violations.append(f"{path.relative_to(ROOT)}: a public header includes \"{target}\"")
    # The examples and the Python bindings use the public API only: no project includes, and no
    # internal module through <...>.
    angle = re.compile(r'^\s*#\s*include\s*<([^>]+)>', re.M)
    for path in sorted((ROOT / "examples").glob("*.cpp")) + sorted((ROOT / "python" / "src").glob("*.cpp")):
        text = path.read_text(errors="replace")
        for target in INCLUDE.findall(text) + [t for t in angle.findall(text) if t.split("/")[0] in MODULES]:
            violations.append(f"{path.relative_to(ROOT)}: includes \"{target}\" (only <mars/...>)")
    if args.list:
        for (src, dst), n in sorted(graph.items()):
            flag = "" if dst in ALLOWED[src] else "   <-- not allowed"
            print(f"{src:>6} -> {dst:<6} {n:4d}{flag}")
    for v in sorted(violations):
        print(v)
    if violations:
        print(f"{len(violations)} layering violation(s)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
