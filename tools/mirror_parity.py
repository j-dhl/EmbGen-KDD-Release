#!/usr/bin/env python3
"""Mode-aware parity checker for GitHub mirrors.

Compares a mirror repository against the upstream it was mirrored from and
reports, per path, every difference in content (blob SHA) and file mode
(100644 / 100755 / 120000 / 160000), plus paths that exist on only one side.

Files that had to be relocated during mirroring (for example large binaries
stored as base64 payloads under .mirror-binary/) are described in a
relocation map, so their parts are fetched, decoded and compared against the
upstream blob instead of being reported as drift.

This script must live outside the mirror repositories: committing it into a
mirror would itself break the parity it checks.

Usage:
    export GITHUB_TOKEN=...    # read access to both repos (needed if private)
    python tools/mirror_parity.py \
        --upstream daynis-olman/virtual-environments@main \
        --mirror j-dhl/virtual-environments@main \
        --relocations tools/relocations.virtual-environments.json

Exit codes:
    0  parity
    1  differences found
    2  error (bad input, network, authentication)

Relocation map format (JSON):

    {
      "relocations": [
        {
          "upstream": "docs/resources/askOnError.png",
          "mirror": [".mirror-binary/docs/resources/askOnError.png.b64"],
          "encoding": "base64"
        },
        {
          "upstream": "package-lock.json",
          "mirror": [".mirror-binary/package-lock.json.b64.gz.part01", "...part16"],
          "encoding": "base64+gzip"
        }
      ],
      "mirror_only": [".mirror-binary/README.md"]
    }

`mirror` lists the parts in reassembly order; their bytes are concatenated
(whitespace in base64 payloads is ignored) before decoding. Supported
encodings:

    base64        parts are base64 text
    base64+gzip   parts are base64 text wrapping a gzip stream
    raw           parts are the bytes themselves (chunked verbatim)

`mirror_only` (or repeated --allow-extra globs) lists paths that are expected
only in the mirror, such as the relocation README.
"""

from __future__ import annotations

import argparse
import base64
import fnmatch
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_API = "https://api.github.com"
# Statuses worth retrying: transient server errors and throttling.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class ParityError(Exception):
    """Fatal problem: bad input, authentication failure or unreachable API."""


# --------------------------------------------------------------------------- #
# GitHub access
# --------------------------------------------------------------------------- #


class GitHub:
    def __init__(self, token: str | None, api_url: str = DEFAULT_API,
                 max_attempts: int = 4, base_delay: float = 0.5,
                 max_delay: float = 8.0):
        self.token = token
        self.api_url = api_url.rstrip("/")
        self.max_attempts = max(1, max_attempts)
        self.base_delay = base_delay
        self.max_delay = max_delay

    def _retry_delay(self, exc: Exception | None, attempt: int) -> float | None:
        """Seconds to wait before retrying, or None when retrying is futile.

        None means the server asked for a longer pause than max_delay (a
        rate-limit reset minutes away, for example). Sleeping less than that
        cannot succeed, so the caller should fail immediately with the real
        status rather than burn attempts and wall-clock time.
        """
        headers = getattr(exc, "headers", None) if exc is not None else None
        if headers is not None:
            wanted: float | None = None
            retry_after = headers.get("Retry-After")
            if retry_after:
                try:
                    wanted = float(retry_after)
                except (TypeError, ValueError):
                    wanted = None
            if wanted is None:
                reset = headers.get("X-RateLimit-Reset")
                if reset:
                    try:
                        remaining = float(reset) - time.time()
                        wanted = remaining if remaining > 0 else None
                    except (TypeError, ValueError):
                        wanted = None
            if wanted is not None:
                return wanted if wanted <= self.max_delay else None
        return min(self.base_delay * (2 ** (attempt - 1)), self.max_delay)

    def _request(self, path: str) -> dict:
        url = f"{self.api_url}{path}"
        attempt = 0
        while True:
            attempt += 1
            req = urllib.request.Request(url)
            req.add_header("Accept", "application/vnd.github+json")
            req.add_header("User-Agent", "mirror-parity")
            if self.token:
                req.add_header("Authorization", f"Bearer {self.token}")
            try:
                with urllib.request.urlopen(req, timeout=60) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:300]
                rate_limited = exc.code == 403 and "rate limit" in detail.lower()
                retryable = exc.code in RETRYABLE_STATUS or rate_limited
                if retryable and attempt < self.max_attempts:
                    delay = self._retry_delay(exc, attempt)
                    if delay is not None:
                        time.sleep(delay)
                        continue
                if exc.code == 401:
                    raise ParityError(
                        f"HTTP 401 for {url}: bad credentials; the token is invalid, "
                        f"expired or has no access: {detail}") from exc
                if exc.code == 403:
                    hint = " (rate limited: set GITHUB_TOKEN)" if rate_limited else ""
                    raise ParityError(f"HTTP 403 for {url}{hint}: {detail}") from exc
                if exc.code == 404:
                    if self.token:
                        hint = ("repository, ref or path not found (a token is set, so "
                                "check it can read this repository)")
                    else:
                        hint = ("repository, ref or path not found; private "
                                "repositories need GITHUB_TOKEN, set it in the "
                                "environment or pass --token-env")
                    raise ParityError(f"HTTP 404 for {url}: {hint}") from exc
                raise ParityError(f"HTTP {exc.code} for {url}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < self.max_attempts:
                    delay = self._retry_delay(None, attempt)
                    if delay is not None:
                        time.sleep(delay)
                        continue
                reason = getattr(exc, "reason", exc)
                raise ParityError(f"cannot reach {url}: {reason}") from exc

    def default_branch(self, repo: str) -> str:
        owner, name = _split_repo(repo)
        return self._request(f"/repos/{owner}/{name}")["default_branch"]

    def commit_tree(self, repo: str, ref: str) -> tuple[str, str]:
        """Return (commit_sha, root_tree_sha) for a branch, tag or commit."""
        owner, name = _split_repo(repo)
        data = self._request(f"/repos/{owner}/{name}/commits/{urllib.parse.quote(ref)}")
        return data["sha"], data["commit"]["tree"]["sha"]

    def tree(self, repo: str, tree_sha: str, recursive: bool) -> dict:
        owner, name = _split_repo(repo)
        suffix = "?recursive=1" if recursive else ""
        return self._request(f"/repos/{owner}/{name}/git/trees/{tree_sha}{suffix}")

    def blob_bytes(self, repo: str, blob_sha: str) -> bytes:
        owner, name = _split_repo(repo)
        data = self._request(f"/repos/{owner}/{name}/git/blobs/{blob_sha}")
        if data.get("encoding") != "base64":
            # GitHub returns encoding "none" with empty content above the
            # contents API size limit. Decoding that would silently compare
            # an empty payload, so refuse instead.
            raise ParityError(
                f"blob {blob_sha} was not returned inline by the contents API "
                f"(encoding={data.get('encoding')!r}, size={data.get('size')!r})")
        content = data.get("content", "")
        return base64.b64decode("".join(content.split()))


def _split_repo(spec: str) -> tuple[str, str]:
    if spec.count("/") != 1:
        raise ParityError(f"expected 'owner/repo', got {spec!r}")
    owner, name = spec.split("/")
    if not owner or not name:
        raise ParityError(f"expected 'owner/repo', got {spec!r}")
    return owner, name


def parse_target(text: str) -> tuple[str, str | None]:
    """Parse 'owner/repo' or 'owner/repo@ref'."""
    if "@" in text:
        repo, ref = text.rsplit("@", 1)
        if not ref:
            raise ParityError(f"empty ref in {text!r}")
        return repo, ref
    return text, None


# --------------------------------------------------------------------------- #
# Tree enumeration
# --------------------------------------------------------------------------- #


def list_entries(gh: GitHub, repo: str, ref: str | None) -> dict:
    """Return (info, entries) where entries maps path -> {mode, type, sha}.

    The recursive tree API truncates large repositories, so a truncated
    response is discarded and the tree is walked directory by directory.
    """
    if ref is None:
        ref = gh.default_branch(repo)
    commit_sha, root_sha = gh.commit_tree(repo, ref)

    data = gh.tree(repo, root_sha, recursive=True)
    entries: dict[str, dict] = {}
    if not data.get("truncated"):
        for node in data["tree"]:
            entries[node["path"]] = {
                "mode": node["mode"],
                "type": node["type"],
                "sha": node["sha"],
            }
    else:
        # Truncated: walk every directory separately. Slower but complete.
        stack: list[tuple[str, str]] = [(root_sha, "")]
        while stack:
            tree_sha, prefix = stack.pop()
            for node in gh.tree(repo, tree_sha, recursive=False)["tree"]:
                path = f"{prefix}{node['path']}"
                entries[path] = {
                    "mode": node["mode"],
                    "type": node["type"],
                    "sha": node["sha"],
                }
                if node["type"] == "tree":
                    stack.append((node["sha"], path + "/"))

    info = {
        "repo": repo,
        "ref": ref,
        "commit": commit_sha,
        "tree": root_sha,
        "entries": len(entries),
        "truncated": bool(data.get("truncated")),
    }
    return info, entries


def git_blob_sha(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode()
    return hashlib.sha1(header + data).hexdigest()


def is_leaf(entry: dict) -> bool:
    return entry["type"] != "tree"


# --------------------------------------------------------------------------- #
# Relocation map
# --------------------------------------------------------------------------- #


def load_relocations(path: str | None) -> dict:
    if path is None:
        return {"relocations": [], "mirror_only": []}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
    except OSError as exc:
        raise ParityError(f"cannot read relocation map {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise ParityError(f"invalid JSON in {path}: {exc}") from exc

    relocations = data.get("relocations", [])
    for spec in relocations:
        if "upstream" not in spec or not spec.get("mirror"):
            raise ParityError(f"relocation needs 'upstream' and 'mirror': {spec}")
        if isinstance(spec["mirror"], str):
            spec["mirror"] = [spec["mirror"]]
        spec.setdefault("encoding", "base64")
        if spec["encoding"] not in {"base64", "base64+gzip", "raw"}:
            raise ParityError(f"unknown encoding {spec['encoding']!r} in {spec}")
    return {"relocations": relocations, "mirror_only": data.get("mirror_only", [])}


def decode_parts(gh: GitHub, repo: str, parts: list[dict], encoding: str) -> bytes:
    raw = b"".join(gh.blob_bytes(repo, part["sha"]) for part in parts)
    if encoding == "raw":
        return raw
    try:
        decoded = base64.b64decode(b"".join(raw.split()), validate=False)
    except Exception as exc:  # noqa: BLE001 - surface any decode failure as a finding
        raise ParityError(f"base64 decode failed: {exc}") from exc
    if encoding == "base64+gzip":
        try:
            return gzip.decompress(decoded)
        except OSError as exc:
            raise ParityError(f"gzip decode failed: {exc}") from exc
    return decoded


# --------------------------------------------------------------------------- #
# Comparison
# --------------------------------------------------------------------------- #


def compare(upstream: dict, mirror: dict, relocations: dict, allow_extra: list[str],
            gh: GitHub | None = None, mirror_repo: str | None = None) -> list[dict]:
    findings: list[dict] = []
    specs = {spec["upstream"]: spec for spec in relocations["relocations"]}
    part_paths = {part for spec in relocations["relocations"] for part in spec["mirror"]}
    allowed = list(relocations.get("mirror_only", [])) + list(allow_extra)

    def allowed_path(path: str) -> bool:
        return any(fnmatch.fnmatchcase(path, pattern) for pattern in allowed)

    for path in sorted(upstream):
        entry = upstream[path]
        if path in specs:
            continue
        node = mirror.get(path)
        if not is_leaf(entry):
            # A directory replaced by a file cannot be seen from the leaf
            # loops: the upstream side skips trees and the mirror side skips
            # paths that exist upstream.
            if node is not None and is_leaf(node):
                findings.append({"kind": "type", "path": path,
                                 "upstream": entry, "mirror": node})
            continue
        if node is None:
            findings.append({"kind": "missing", "path": path,
                             "upstream": entry, "mirror": None})
            continue
        if node["type"] != entry["type"]:
            findings.append({"kind": "type", "path": path,
                             "upstream": entry, "mirror": node})
            continue
        if node["mode"] != entry["mode"]:
            findings.append({"kind": "mode", "path": path,
                             "upstream": entry, "mirror": node})
        if node["sha"] != entry["sha"]:
            findings.append({"kind": "content", "path": path,
                             "upstream": entry, "mirror": node})

    for path in sorted(mirror):
        entry = mirror[path]
        if not is_leaf(entry) or path in part_paths or path in upstream:
            continue
        if allowed_path(path):
            continue
        findings.append({"kind": "extra", "path": path,
                         "upstream": None, "mirror": entry})

    for spec in relocations["relocations"]:
        upstream_path = spec["upstream"]
        entry = upstream.get(upstream_path)
        if entry is None:
            findings.append({"kind": "relocation-missing-upstream",
                             "path": upstream_path, "upstream": None, "mirror": None})
            continue
        if not is_leaf(entry):
            findings.append({"kind": "relocation-not-file",
                             "path": upstream_path, "upstream": entry, "mirror": None})
            continue
        parts = [mirror.get(part) for part in spec["mirror"]]
        absent = [p for p, node in zip(spec["mirror"], parts) if node is None]
        if absent:
            findings.append({"kind": "relocation-missing-part", "path": upstream_path,
                             "upstream": entry, "mirror": None,
                             "detail": ", ".join(absent)})
            continue
        expected_mode = spec.get("mode", "100644")
        for part, node in zip(spec["mirror"], parts):
            if node["mode"] != expected_mode:
                findings.append({"kind": "relocation-mode", "path": part,
                                 "upstream": {"mode": expected_mode},
                                 "mirror": node})
        if gh is None or mirror_repo is None:
            continue
        try:
            data = decode_parts(gh, mirror_repo, parts, spec["encoding"])
        except ParityError as exc:
            findings.append({"kind": "relocation-decode", "path": upstream_path,
                             "upstream": entry, "mirror": None, "detail": str(exc)})
            continue
        actual = git_blob_sha(data)
        if actual != entry["sha"]:
            findings.append({"kind": "relocation-content", "path": upstream_path,
                             "upstream": entry,
                             "mirror": {"sha": actual, "mode": expected_mode,
                                        "type": "blob"}})
    return findings


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #

LABELS = {
    "missing": "MISSING   ",
    "extra": "EXTRA     ",
    "mode": "MODE      ",
    "content": "CONTENT   ",
    "type": "TYPE      ",
    "relocation-missing-upstream": "RELOC-SRC ",
    "relocation-not-file": "RELOC-SRC ",
    "relocation-missing-part": "RELOC-PART",
    "relocation-mode": "RELOC-MODE",
    "relocation-content": "RELOC-CONT",
    "relocation-decode": "RELOC-DEC ",
}


def describe(finding: dict) -> str:
    kind = finding["kind"]
    label = LABELS[kind]
    if kind == "mode":
        return (f"{label} {finding['path']}  "
                f"upstream={finding['upstream']['mode']} mirror={finding['mirror']['mode']}")
    if kind == "content":
        return (f"{label} {finding['path']}  "
                f"upstream={finding['upstream']['sha']} mirror={finding['mirror']['sha']}")
    if kind == "relocation-content":
        return (f"{label} {finding['path']}  "
                f"expected={finding['upstream']['sha']} decoded={finding['mirror']['sha']}")
    if kind == "relocation-mode":
        return (f"{label} {finding['path']}  expected={finding['upstream']['mode']} "
                f"mirror={finding['mirror']['mode']}")
    if kind in {"relocation-missing-part", "relocation-decode"}:
        return f"{label} {finding['path']}  {finding.get('detail', '')}"
    return f"{label} {finding['path']}"


# Fields that make up a recorded verification. 'checked_at' is deliberately
# absent: it says when the state was seen, not what was seen, so re-checking
# an unchanged leg must not rewrite the file just to move the timestamp.
LEDGER_STATE_SIDES = ("repo", "ref", "commit", "tree")


def ledger_state(entry: dict | None) -> tuple:
    """Reduce an entry to the state it records, or () when unusable."""
    if not isinstance(entry, dict):
        return ()
    sides = []
    for side in ("upstream", "mirror"):
        value = entry.get(side)
        sides.append(tuple(value.get(field) for field in LEDGER_STATE_SIDES)
                     if isinstance(value, dict) else ())
    return (entry.get("result"), entry.get("relocations"),
            entry.get("expected_tree"), *sides)


def write_ledger(path: str, key: str, up_repo: str, up_info: dict,
                 mir_repo: str, mir_info: dict, relocation_count: int) -> bool:
    """Record the state a passing leg was verified at.

    Only a parity result calls this, so a failing leg leaves the last good
    anchor in place. That is what lets a later run tell staleness (upstream
    moved, mirror did not) apart from real drift (the mirror moved under a
    fixed upstream).

    Returns whether the file was written. An entry whose state (commits, refs,
    trees, relocation count, expected tree) is already what was just verified
    is left byte-for-byte alone, so a routine run does not churn the tracked
    ledger or refresh 'checked_at' without cause.
    """
    from datetime import datetime, timezone

    entry = {
        "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds")
                              .replace("+00:00", "Z"),
        "result": "parity",
        "relocations": relocation_count,
        "upstream": {"repo": up_repo, "ref": up_info["ref"],
                     "commit": up_info["commit"], "tree": up_info["tree"]},
        "mirror": {"repo": mir_repo, "ref": mir_info["ref"],
                   "commit": mir_info["commit"], "tree": mir_info["tree"]},
        # The mirror root tree the recorded upstream commit demands. Equal to
        # the mirror tree at the moment this entry was written; kept apart so
        # the two anchors can be compared separately later.
        "expected_tree": mir_info["tree"],
    }

    data: dict = {"legs": {}}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
        if isinstance(loaded, dict) and isinstance(loaded.get("legs"), dict):
            data = loaded
    except OSError:
        pass
    except json.JSONDecodeError:
        pass  # a corrupt ledger is replaced rather than blocking the record

    legs = data.setdefault("legs", {})
    if ledger_state(legs.get(key)) == ledger_state(entry):
        return False

    legs[key] = entry
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report content and mode differences between a GitHub "
                    "mirror and its upstream, honouring relocated files.",
    )
    parser.add_argument("--upstream", required=True,
                        help="upstream as owner/repo[@ref]")
    parser.add_argument("--mirror", required=True,
                        help="mirror as owner/repo[@ref]")
    parser.add_argument("--relocations", help="relocation map JSON file")
    parser.add_argument("--allow-extra", action="append", default=[],
                        metavar="GLOB",
                        help="mirror-only path glob to accept (repeatable)")
    parser.add_argument("--json", action="store_true", dest="as_json",
                        help="emit machine-readable JSON")
    parser.add_argument("--token-env", default="GITHUB_TOKEN",
                        help="environment variable holding the token "
                             "(default: GITHUB_TOKEN)")
    parser.add_argument("--max-attempts", type=int, default=4,
                        help="attempts per request on 429/5xx/network errors "
                             "(default: 4)")
    parser.add_argument("--retry-delay", type=float, default=0.5,
                        help="base backoff in seconds, doubled per attempt "
                             "(default: 0.5)")
    parser.add_argument("--api-url", default=DEFAULT_API,
                        help=f"API base URL (default: {DEFAULT_API})")
    parser.add_argument("--ledger",
                        help="record the verified state in this ledger file "
                             "when the leg passes and that state differs "
                             "from what is already recorded")
    parser.add_argument("--ledger-key",
                        help="key to store under in the ledger "
                             "(default: the mirror repository name)")
    args = parser.parse_args(argv)

    try:
        token = os.environ.get(args.token_env, "") or os.environ.get("GH_TOKEN", "")
        gh = GitHub(token or None, args.api_url,
                    max_attempts=args.max_attempts, base_delay=args.retry_delay)

        up_repo, up_ref = parse_target(args.upstream)
        mir_repo, mir_ref = parse_target(args.mirror)
        relocations = load_relocations(args.relocations)

        up_info, up_entries = list_entries(gh, up_repo, up_ref)
        mir_info, mir_entries = list_entries(gh, mir_repo, mir_ref)
        findings = compare(up_entries, mir_entries, relocations, args.allow_extra,
                           gh=gh, mirror_repo=mir_repo)
    except ParityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    summary: dict[str, int] = {}
    for finding in findings:
        summary[finding["kind"]] = summary.get(finding["kind"], 0) + 1

    if args.ledger and not findings:
        key = args.ledger_key or mir_repo.split("/")[-1]
        try:
            write_ledger(args.ledger, key, up_repo, up_info, mir_repo, mir_info,
                         len(relocations["relocations"]))
        except OSError as exc:
            print(f"warning: cannot update ledger {args.ledger}: {exc}",
                  file=sys.stderr)

    if args.as_json:
        print(json.dumps({
            "upstream": up_info,
            "mirror": mir_info,
            "relocations": len(relocations["relocations"]),
            "findings": findings,
            "summary": summary,
            "parity": not findings,
        }, indent=2))
    else:
        print(f"upstream  {up_repo}@{up_info['ref']}  "
              f"commit={up_info['commit'][:8]} tree={up_info['tree'][:8]} "
              f"entries={up_info['entries']}")
        print(f"mirror    {mir_repo}@{mir_info['ref']}  "
              f"commit={mir_info['commit'][:8]} tree={mir_info['tree'][:8]} "
              f"entries={mir_info['entries']}")
        if up_info["truncated"] or mir_info["truncated"]:
            print("note      tree listing was truncated by the API; "
                  "walked directory by directory instead")
        print(f"relocations {len(relocations['relocations'])}")
        print()
        if findings:
            for finding in findings:
                print(describe(finding))
            print()
            detail = ", ".join(f"{kind}={count}" for kind, count in sorted(summary.items()))
            print(f"RESULT: MISMATCH ({len(findings)} finding(s): {detail})")
        else:
            print("RESULT: PARITY (no content or mode differences)")

    return 0 if not findings else 1


if __name__ == "__main__":
    sys.exit(main())
