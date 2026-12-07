#!/usr/bin/env python3
"""Run every mirror-parity leg in one pass and report each exit code.

Reads tools/mirror_matrix.json (or --matrix PATH), runs tools/mirror_parity.py
once per leg as a child process, and prints one line per leg plus a summary.
Running each leg as its own process keeps the exit codes exactly what a manual
run would produce: 0 parity, 1 drift, 2 error.

Each leg is also checked against tools/mirror_ledger.json, the state it was
last verified at. That turns "everything changed" into an answer: if upstream
moved but the mirror did not, the differences are staleness rather than a
broken mirror. A passing leg rewrites its own ledger entry only when the
state it records changed; a failing leg leaves the last good anchor alone.

A leg reads both repositories through the checker, so --backend git gives the
whole pass for free: every side is an anonymous clone listed with `git ls-tree`
and the REST API is never called. Use --backend api for private mirrors.

Each leg also reports which backend read it, so an --backend auto fallback to
the API (the only path that spends quota) is visible instead of silent.

Branch and tag names are compared alongside the pinned ref (--refs), so a
branch that exists only on the mirror is a finding instead of an invisible
difference. A leg's matrix entry can list allow_refs globs for refs that are
expected to differ.

A leg read through the API reports the rate limit it saw (quota:), and every
leg shares one HTTP cache (--cache) that revalidates with If-None-Match. Under
a token an unchanged response comes back as a free 304; anonymously a 304 still
spends budget, which the line says plainly instead of implying otherwise.

The tracked ledger says when each leg's state last changed. When it was last
confirmed is a different fact and lives in an untracked side file (--seen),
written on every passing leg, so repeated runs can print a precise "last
verified" without rewriting the ledger on each pass. It is read back after each
leg runs, so a leg that just passed reports this run's time while a leg that
failed still reports its last successful verification.

Usage:
    export GITHUB_TOKEN=...        # read access to the private mirrors
    python tools/run_mirror_matrix.py
    python tools/run_mirror_matrix.py --backend git   # no API quota spent
    python tools/run_mirror_matrix.py --only virtual-environments
    python tools/run_mirror_matrix.py --json
    python tools/run_mirror_matrix.py --no-ledger   # do not read or write it

Exit codes: 0 every leg clean, 1 at least one leg drifted, 2 at least one leg
errored (an error outranks drift, because it means a leg was not measured).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKER = os.path.join(HERE, "mirror_parity.py")
DEFAULT_MATRIX = os.path.join(HERE, "mirror_matrix.json")
DEFAULT_LEDGER = os.path.join(HERE, "mirror_ledger.json")
DEFAULT_SEEN = os.path.join(HERE, ".mirror_ledger_seen.json")
DEFAULT_CACHE = os.path.join(HERE, ".mirror_api_cache.json")
STATUS = {0: "PARITY", 1: "MISMATCH", 2: "ERROR"}
COMMIT_RE = re.compile(r"^(upstream|mirror)\s+\S+\s+commit=([0-9a-f]{8})\b",
                       re.MULTILINE)
BACKEND_RE = re.compile(r"^backend\s+(\w+)", re.MULTILINE)
QUOTA_RE = re.compile(r"^quota\s+(.+)$", re.MULTILINE)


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


def load_legs(path: str) -> dict:
    """Return the legs of a ledger or seen file, or {} when unreadable."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {}
    legs = data.get("legs") if isinstance(data, dict) else None
    return legs if isinstance(legs, dict) else {}


def commit_prefixes(text: str) -> dict:
    """Pull the 8-character commit prefixes out of a checker report."""
    found: dict[str, str] = {}
    for side, sha in COMMIT_RE.findall(text):
        found.setdefault(side, sha)
    return found


def backend_of(text: str) -> str | None:
    """Return the backend a leg reports, or None when it reported none."""
    match = BACKEND_RE.search(text)
    return match.group(1) if match else None


def quota_of(text: str) -> str | None:
    """Return the rate-limit line a leg reported, or None for a git leg."""
    match = QUOTA_RE.search(text)
    return match.group(1).strip() if match else None


def as_of(recorded: dict, last_seen: str | None) -> str:
    """The moment the recorded state appeared, plus when it was last confirmed.

    Ledgers written before the timestamp was split carry 'checked_at', which
    named the last verification rather than the last change; it is read as the
    anchor so an old file still says something true.
    """
    anchor = str(recorded.get("state_changed_at")
                 or recorded.get("checked_at") or "unknown")
    if last_seen and last_seen != anchor:
        return f"{anchor} (last verified {last_seen})"
    return anchor


def ledger_note(recorded: dict | None, upstream_prefix: str | None,
                mirror_prefix: str | None,
                last_seen: str | None = None) -> str | None:
    """Explain what moved since the leg was last verified at parity."""
    if not recorded or not upstream_prefix or not mirror_prefix:
        return None
    up_was = (recorded.get("upstream") or {}).get("commit", "")[:8]
    mirror_was = (recorded.get("mirror") or {}).get("commit", "")[:8]
    when = as_of(recorded, last_seen)
    up_moved = bool(up_was) and upstream_prefix != up_was
    mirror_moved = bool(mirror_was) and mirror_prefix != mirror_was
    if up_moved and mirror_moved:
        return (f"both moved since {when} (upstream {up_was}->{upstream_prefix}, "
                f"mirror {mirror_was}->{mirror_prefix}); differences cannot be "
                f"attributed to either side")
    if up_moved:
        return (f"upstream advanced since {when} ({up_was}->{upstream_prefix}) and "
                f"the mirror did not: differences are staleness, not mirror drift")
    if mirror_moved:
        return (f"mirror changed under a fixed upstream since {when} "
                f"({mirror_was}->{mirror_prefix}): differences are mirror drift")
    return f"unchanged since {when}"


def build_command(leg: dict, ledger: str | None, backend: str = "auto",
                  seen: str | None = None, refs: str = "mirror",
                  cache: str | None = None) -> list[str]:
    cmd = [sys.executable, CHECKER,
           "--upstream", leg["upstream"], "--mirror", leg["mirror"],
           "--backend", backend, "--refs", refs]
    if cache:
        cmd += ["--cache", cache]
    if leg.get("relocations"):
        cmd += ["--relocations", leg["relocations"]]
    for glob in leg.get("allow_extra", []):
        cmd += ["--allow-extra", glob]
    for ref in leg.get("allow_refs", []):
        cmd += ["--allow-ref", ref]
    if ledger or seen:
        cmd += ["--ledger-key", leg["name"]]
    if ledger:
        cmd += ["--ledger", ledger]
    if seen:
        cmd += ["--seen", seen]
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
    parser.add_argument("--ledger", default=DEFAULT_LEDGER,
                        help="ledger of last verified state "
                             "(default: tools/mirror_ledger.json)")
    parser.add_argument("--seen", default=DEFAULT_SEEN,
                        help="where each leg records when it was last verified "
                             "at parity, outside the tracked ledger "
                             "(default: tools/.mirror_ledger_seen.json)")
    parser.add_argument("--no-ledger", action="store_true",
                        help="neither read nor update the ledger or the "
                             "last-seen record")
    parser.add_argument("--backend", choices=("auto", "api", "git"), default="auto",
                        help="how each leg reads the repositories; 'git' spends "
                             "no API quota (default: auto)")
    parser.add_argument("--refs", choices=("none", "mirror", "strict"),
                        default="mirror",
                        help="compare branch and tag names too: 'mirror' fails "
                             "on refs only the mirror has, 'strict' also fails "
                             "on upstream refs the mirror lacks (default: mirror)")
    parser.add_argument("--cache", default=DEFAULT_CACHE,
                        help="HTTP cache every leg revalidates with If-None-Match "
                             "(default: tools/.mirror_api_cache.json)")
    parser.add_argument("--no-cache", action="store_true",
                        help="read everything afresh; no If-None-Match, no cache "
                             "file written")
    args = parser.parse_args(argv)

    ledger_path = None if args.no_ledger else args.ledger
    seen_path = None if args.no_ledger else args.seen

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

    recorded = load_legs(ledger_path) if ledger_path else {}

    results: list[dict] = []
    for leg in legs:
        completed = subprocess.run(build_command(leg, ledger_path, args.backend,
                                                 seen_path, args.refs,
                                                 None if args.no_cache else args.cache),
                                   capture_output=True, text=True)
        result = {
            "name": leg["name"],
            "exit": completed.returncode,
            "status": STATUS.get(completed.returncode, "ERROR"),
            "backend": backend_of(completed.stdout),
            "quota": quota_of(completed.stdout),
            "summary": last_meaningful_line(completed.stdout),
            "stderr": completed.stderr.strip(),
        }
        prefixes = commit_prefixes(completed.stdout)
        # Read after the leg, not before: a leg that passed has just written
        # this run's time, and one that failed wrote nothing, so the value is
        # its last successful verification in either case.
        seen = load_legs(seen_path) if seen_path else {}
        note = ledger_note(recorded.get(leg["name"]), prefixes.get("upstream"),
                           prefixes.get("mirror"),
                           (seen.get(leg["name"]) or {}).get("last_seen"))
        if note:
            result["ledger_note"] = note
        results.append(result)
        if not args.as_json:
            if args.verbose:
                print(f"--- {leg['name']} ---")
                print(completed.stdout.rstrip())
                if completed.stderr.strip():
                    print(completed.stderr.rstrip())
                print()
            print(f"{leg['name']:<32} exit={result['exit']}  {result['status']}"
                  f"  backend={result['backend'] or '?'}  {result['summary']}")
            if result["quota"]:
                print(f"{'':<32} quota: {result['quota']}")
            if note:
                print(f"{'':<32} ledger: {note}")
            if completed.returncode == 2 and completed.stderr.strip():
                print(f"{'':<32} {completed.stderr.strip().splitlines()[0]}")

    overall = summarise(results)
    if args.as_json:
        print(json.dumps({"legs": results, "overall_exit": overall}, indent=2))
    else:
        counts = {code: sum(1 for r in results if r["exit"] == code) for code in (0, 1, 2)}
        git_legs = sum(1 for r in results if r["backend"] == "git")
        api_legs = [r["name"] for r in results if r["backend"] == "api"]
        print()
        if api_legs and args.backend == "auto":
            print(f"note: {len(api_legs)} leg(s) fell back to the REST API and spent "
                  f"quota ({', '.join(api_legs)}); only public repositories can "
                  f"be read with git, and --backend api says so on purpose")
        print(f"{len(results)} leg(s): {counts[0]} parity, {counts[1]} mismatch, "
              f"{counts[2]} error -> overall exit {overall}")
        print(f"backends: {git_legs} git, {len(api_legs)} api")
    return overall


if __name__ == "__main__":
    sys.exit(main())
