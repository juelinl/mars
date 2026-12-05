#!/usr/bin/env python3
"""Checks (or with --fix, applies) clang-format on the project's C++ sources.

    tools/check_format.py [--fix] [--clang-format BINARY]

Covers tracked *.cpp, *.hpp, *.h and *.cu files outside the vendored code (cpp/third_party,
cpp/core/rabitq), using the repository's .clang-format. Exit status 1 lists the
files that need formatting.
"""
import argparse, pathlib, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
SUFFIXES = {".cpp", ".hpp", ".h", ".cu", ".cuh"}
EXCLUDED = ("cpp/third_party/", "cpp/core/rabitq/")  # vendored code keeps its own formatting


def sources():
    try:
        listed = subprocess.run(["git", "ls-files"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.split()
    except (OSError, subprocess.CalledProcessError):  # not a git checkout: walk the tree
        # (build directories, whose names start with "build", hold generated sources: skipped)
        listed = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                  if p.is_file() and not p.relative_to(ROOT).parts[0].startswith("build")]
    return sorted(p for p in listed if pathlib.Path(p).suffix in SUFFIXES and not p.startswith(EXCLUDED))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fix", action="store_true")
    parser.add_argument("--clang-format", default="clang-format")
    args = parser.parse_args()
    files = sources()
    if args.fix:
        subprocess.run([args.clang_format, "-i", "--style=file", *files], cwd=ROOT, check=True)
        print(f"formatted {len(files)} files")
        return 0
    bad = []
    for f in files:
        result = subprocess.run([args.clang_format, "--dry-run", "-Werror", "--style=file", f], cwd=ROOT, capture_output=True)
        if result.returncode:
            bad.append(f)
    if bad:
        print("needs clang-format (tools/check_format.py --fix):")
        print("\n".join("  " + f for f in bad))
        return 1
    print(f"{len(files)} files formatted")
    return 0


if __name__ == "__main__":
    sys.exit(main())
