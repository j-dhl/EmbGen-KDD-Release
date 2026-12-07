#!/usr/bin/env python3
"""Run every mirror-parity leg in one pass and report each exit code.

Reads tools/mirror_matrix.json (or --matrix PATH), runs tools/mirror_parity.py
once per leg as a child process, and prints one line per leg plus a summary.
Running each leg as its own process keeps the exit codes exactly what a manual
run would produce: 0 parity, 1 drift, 2 error.

Usage:
    export GITHUB_TOKEN=...        # read access to the private mirrors
    python tools/run_mirror_matrix.py
    python tools/run_mirror_matrix.py --only virtual-environments
    python tools/run_mirror_matrix.py --json

Exit codes: 0 every leg clean, 1 at least one leg drifted, 2 at least one leg
errored (an error outranks drift, because it means a leg was not measured).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKER = os.path.join(HERE, "mirror_parity.py")
DEFAULT_MATRIX = os.path.join(HERE, "mirror_matrix.json")
STATUS = {0: "PARITY", 1: "MISMATCH", 2: "ERROR"}


class MatrixError(Exception):
    pass


def load_matrix(path: str) -> list[dict]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise MatrixError(f"cannot read matrix {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise MatrixError(f"invalid JSON in {path}: {exc}") from exc

    legs = data.get("legs", [])
    if not legs:
        raise MatrixError(f"matrix {path} defines no legs")

    base = os.path.dirname(os.path.abspath(path))
    names = set()
    for leg in legs:
        for key in ("name", "upstream", "mirror"):
            if not leg.get(key):
                raise MatrixError(f"leg missing {key!r}: {leg}")
        if leg["name"] in names:
            raise MatrixError(f"duplicate leg name {leg['name']!r}")
        names.add(leg["name"])
        relocations = leg.get("relocations")
        if relocations and not os.path.isabs(relocations):
            leg["relocations"] = os.path.join(base, relocations)
    return legs


def build_command(leg: dict) -> list[str]:
    cmd = [sys.executable, CHECKER,
           "--upstream", leg["upstream"], "--mirror", leg["mirror"]]
    if leg.get("relocations"):
        cmd += ["--relocations", leg["relocations"]]
    for glob in leg.get("allow_extra", []):
        cmd += ["--allow-extra", glob]
    return cmd


def summarise(results: list[dict]) -> int:
    codes = [result["exit"] for result in results]
    if any(code == 2 for code in codes):
        return 2
    if any(code == 1 for code in codes):
        return 1
    return 0


def last_meaningful_line(text: str) -> str:
    for line in reversed([line.strip() for line in text.splitlines() if line.strip()]):
        return line
    return ""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run every mirror parity leg and report the exit codes.")
    parser.add_argument("--matrix", default=DEFAULT_MATRIX,
                        help="matrix JSON file (default: tools/mirror_matrix.json)")
    parser.add_argument("--only", action="append", default=[], metavar="NAME",
                        help="run only these legs (repeatable)")
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="emit a machine-readable summary")
    parser.add_argument("--verbose", action="store_true",
                        help="print each leg's full output")
    args = parser.parse_args(argv)

    try:
        legs = load_matrix(args.matrix)
    except MatrixError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.only:
        unknown = sorted(set(args.only) - {leg["name"] for leg in legs})
        if unknown:
            print(f"error: unknown leg(s) in --only: {', '.join(unknown)}", file=sys.stderr)
            return 2
        legs = [leg for leg in legs if leg["name"] in set(args.only)]

    results: list[dict] = []
    for leg in legs:
        completed = subprocess.run(build_command(leg), capture_output=True, text=True)
        result = {
            "name": leg["name"],
            "exit": completed.returncode,
            "status": STATUS.get(completed.returncode, "ERROR"),
            "summary": last_meaningful_line(completed.stdout),
            "stderr": completed.stderr.strip(),
        }
        results.append(result)
        if not args.as_json:
            if args.verbose:
                print(f"--- {leg['name']} ---")
                print(completed.stdout.rstrip())
                if completed.stderr.strip():
                    print(completed.stderr.rstrip())
                print()
            print(f"{leg['name']:<32} exit={result['exit']}  {result['status']}"
                  f"  {result['summary']}")
            if completed.returncode == 2 and completed.stderr.strip():
                print(f"{'':<32} {completed.stderr.strip().splitlines()[0]}")

    overall = summarise(results)
    if args.as_json:
        print(json.dumps({"legs": results, "overall_exit": overall}, indent=2))
    else:
        counts = {code: sum(1 for r in results if r["exit"] == code) for code in (0, 1, 2)}
        print()
        print(f"{len(results)} leg(s): {counts[0]} parity, {counts[1]} mismatch, "
              f"{counts[2]} error -> overall exit {overall}")
    return overall


if __name__ == "__main__":
    sys.exit(main())
