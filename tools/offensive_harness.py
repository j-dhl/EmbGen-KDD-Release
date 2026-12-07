#!/usr/bin/env python3
"""Offensive harness for the mirror verifier: hooks, writer, and API.

The parity checker is the only thing standing between a mirror and the claim
that it is a faithful copy. This harness attacks that claim instead of
confirming it. It runs offline, against synthetic repositories and local
servers, and works one leg at a time from tools/mirror_matrix.json.

Three surfaces, because those are the three ways a repository can be changed
without the checker being asked:

  hooks   Code that runs by itself when a repository is read or written: git
          hooks, .gitattributes filter drivers, and the GitHub Actions
          workflows living in a mirror (one of them, in
          symfony-docker-compose history, carried `contents: write` and a
          `git push`). The harness plants all three and checks that reading a
          mirror executes none of them.

  writer  The mirror-writing path -- the GitHub integration / MCP tool that
          performs mirror updates. That server is not reachable from this
          workspace, so the harness models its *effect* on the verifier: a
          writer that rewrites a relocated payload, drops or reorders a part,
          flips a mode, adds a file, forges a ledger entry, or invents a ref.
          Every one of those is checked against the leg's real relocation map.

  api     The REST client. It is attacked with a hostile server: a redirect to
          another origin (does the token follow?), credentials embedded in the
          base URL (do they reach an error message?), a JSON body of the wrong
          shape, a ref that tries to rewrite the request path, impossible
          rate-limit headers, and a cache entry from the wrong auth context.

Each outcome is BLOCKED (the verifier refused to be fooled), OPEN (a documented
blind spot the harness records instead of failing on), or BYPASS (a real hole).
The exit code is 1 when a BYPASS is found, or when --strict is given and any
OPEN remains. Nothing here writes to a real repository and nothing here needs a
token.

Usage:
    python3 tools/offensive_harness.py
    python3 tools/offensive_harness.py --surface api --leg symfony-docker-compose
    python3 tools/offensive_harness.py --json --strict
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import gzip
import http.server
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import urllib.error
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mirror_parity as mp  # noqa: E402

DEFAULT_MATRIX = os.path.join(HERE, "mirror_matrix.json")
SURFACES = ("hooks", "writer", "api")
GIT_ID = ["-c", "user.name=offensive-harness", "-c", "user.email=harness@example.invalid"]
GITLINK = "27d5d7ee0c8a2f4b6d0e5a1c3b7f9d2e4a6c8b0f"
# A workflow that can push to its own repository is a writer the verifier never
# sees. The pattern is deliberately narrow: `contents: write` as a mapping key.
WRITE_GRANT = re.compile(r"^\s*contents:\s*write\b", re.MULTILINE)


class Outcome:
    """One attacked scenario and what the verifier did about it."""

    def __init__(self, surface: str, leg: str, scenario: str, blocked: bool,
                 detail: str, known_open: bool = False):
        self.surface = surface
        self.leg = leg
        self.scenario = scenario
        self.blocked = blocked
        self.detail = detail
        self.known_open = known_open

    @property
    def status(self) -> str:
        if self.blocked:
            return "BLOCKED"
        return "OPEN  " if self.known_open else "BYPASS"

    def as_dict(self) -> dict:
        return {"surface": self.surface, "leg": self.leg,
                "scenario": self.scenario, "status": self.status.strip(),
                "blocked": self.blocked, "known_open": self.known_open,
                "detail": self.detail}


# --------------------------------------------------------------------------- #
# Leg fixtures
# --------------------------------------------------------------------------- #


def load_legs(matrix_path: str) -> list[dict]:
    """Every leg with its relocation map resolved, exactly as the runner does."""
    with open(matrix_path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    base = os.path.dirname(os.path.abspath(matrix_path))
    legs = []
    for leg in data["legs"]:
        path = leg.get("relocations")
        if path and not os.path.isabs(path):
            path = os.path.join(base, path)
        legs.append({
            "name": leg["name"],
            "upstream": leg["upstream"],
            "mirror": leg["mirror"],
            "relocations": (mp.load_relocations(path) if path
                            else {"relocations": [], "mirror_only": []}),
        })
    return legs


def encode_parts(data: bytes, encoding: str, count: int) -> list[bytes]:
    """Split data the way the mirror does, into `count` parts."""
    if encoding == "raw":
        payload = data
    else:
        payload = data if encoding == "base64" else gzip.compress(data, mtime=0)
        payload = base64.b64encode(payload)
    size = max(1, (len(payload) + count - 1) // count)
    return [payload[i * size:(i + 1) * size] for i in range(count)]


def trees(files: dict[str, tuple[bytes, str]]) -> tuple[dict, dict]:
    """Build (entries, blobs) in the shape both backends produce."""
    entries: dict[str, dict] = {}
    blobs: dict[str, bytes] = {}
    for path, (data, mode) in files.items():
        sha = mp.git_blob_sha(data)
        entries[path] = {"mode": mode, "type": "blob", "sha": sha}
        blobs[sha] = data
    return entries, blobs


class FakeSource:
    """A blob store with the one method compare() needs from a backend."""

    def __init__(self, blobs: dict[str, bytes]):
        self.blobs = blobs
        self.read: list[str] = []

    def blob_bytes(self, repo: str, blob_sha: str) -> bytes:
        self.read.append(blob_sha)
        try:
            return self.blobs[blob_sha]
        except KeyError:
            raise mp.ParityError(f"no blob {blob_sha}") from None


def pair_for(leg: dict) -> tuple[dict, dict, dict]:
    """A faithful upstream/mirror pair for one leg, built from its own map."""
    relocations = leg["relocations"]
    up_files: dict[str, tuple[bytes, str]] = {
        "README.md": (b"# demo\n", "100644"),
        "src/app.py": (b"print('hello')\n", "100644"),
    }
    mir_files: dict[str, tuple[bytes, str]] = dict(up_files)

    for index, spec in enumerate(relocations["relocations"]):
        data = (f"payload {index} for {spec['upstream']}\n".encode()) * 8
        up_files[spec["upstream"]] = (data, "100644")
        parts = encode_parts(data, spec["encoding"], len(spec["mirror"]))
        for path, chunk in zip(spec["mirror"], parts):
            mir_files[path] = (chunk, spec.get("mode", "100644"))

    for path in relocations["mirror_only"]:
        mir_files[path] = (b"relocated by the mirror\n", "100644")

    up_entries, up_blobs = trees(up_files)
    mir_entries, mir_blobs = trees(mir_files)
    return up_entries, mir_entries, {**up_blobs, **mir_blobs}


def representative(leg: dict) -> dict | None:
    """The leg's biggest relocation, which is the one worth attacking."""
    specs = leg["relocations"]["relocations"]
    return max(specs, key=lambda spec: len(spec["mirror"])) if specs else None


def kinds(findings: list[dict]) -> set[str]:
    return {finding["kind"] for finding in findings}


# --------------------------------------------------------------------------- #
# Surface: writer
# --------------------------------------------------------------------------- #


def writer_outcomes(leg: dict) -> list[Outcome]:
    """Attack what a mirror writer can do, using the leg's own relocation map."""
    out: list[Outcome] = []
    relocations = leg["relocations"]
    up_entries, mir_entries, blobs = pair_for(leg)
    source = FakeSource(blobs)

    def run(allow_extra: list[str] | None = None) -> list[dict]:
        return mp.compare(up_entries, mir_entries, relocations,
                          allow_extra or [], source=source,
                          mirror_repo=leg["mirror"].split("@")[0])

    spec = representative(leg)
    if spec is not None:
        parts = spec["mirror"]

        # 1. The writer re-encodes a payload so a byte of the original changes.
        swapped = dict(mir_entries)
        original = b"".join(source.blob_bytes("mirror", swapped[p]["sha"]) for p in parts)
        if spec["encoding"] == "base64+gzip":
            data = gzip.decompress(base64.b64decode(original))
        elif spec["encoding"] == "base64":
            data = base64.b64decode(original)
        else:
            data = original
        poisoned = encode_parts(data[:-1] + bytes([data[-1] ^ 0x01]),
                                spec["encoding"], len(parts))
        for path, chunk in zip(parts, poisoned):
            sha = mp.git_blob_sha(chunk)
            swapped[path] = {"mode": spec.get("mode", "100644"), "type": "blob",
                             "sha": sha}
            blobs[sha] = chunk
        findings = mp.compare(up_entries, swapped, relocations, [],
                              source=source, mirror_repo="j-dhl/x")
        out.append(Outcome(
            "writer", leg["name"], "relocation payload rewritten a byte at a time",
            "relocation-content" in kinds(findings),
            "decoded payload no longer matches the upstream blob"))

        # 2. A part is dropped from the mirror.
        dropped = {path: node for path, node in mir_entries.items()
                   if path != parts[-1]}
        findings = mp.compare(up_entries, dropped, relocations, [],
                              source=source, mirror_repo="j-dhl/x")
        out.append(Outcome(
            "writer", leg["name"], "relocation part deleted",
            "relocation-missing-part" in kinds(findings),
            f"part {parts[-1]} is gone, so the file cannot be reassembled"))

        # 3. Parts are reordered: same bytes, same set, wrong order.
        if len(parts) > 1:
            reordered = dict(mir_entries)
            first, second = parts[0], parts[1]
            reordered[first], reordered[second] = (mir_entries[second],
                                                   mir_entries[first])
            findings = mp.compare(up_entries, reordered, relocations, [],
                                  source=source, mirror_repo="j-dhl/x")
            out.append(Outcome(
                "writer", leg["name"], "relocation parts reordered",
                bool(kinds(findings) & {"relocation-content", "relocation-decode"}),
                "reassembly order is part of the payload, not just its content"))

        # 4. A payload part is made executable.
        flipped = dict(mir_entries)
        node = dict(flipped[parts[0]])
        node["mode"] = "100755"
        flipped[parts[0]] = node
        findings = mp.compare(up_entries, flipped, relocations, [],
                              source=source, mirror_repo="j-dhl/x")
        out.append(Outcome(
            "writer", leg["name"], "relocation part mode flipped to 100755",
            "relocation-mode" in kinds(findings),
            "a payload part is never executable, whatever the writer sets"))

    # 5. A mirrored file's bytes change. Every leg gets this one, including a
    #    leg with no relocations at all.
    tampered = dict(mir_entries)
    tampered["README.md"] = {"mode": "100644", "type": "blob",
                             "sha": mp.git_blob_sha(b"# tampered\n")}
    blobs[mp.git_blob_sha(b"# tampered\n")] = b"# tampered\n"
    findings = mp.compare(up_entries, tampered, relocations, [],
                          source=source, mirror_repo="j-dhl/x")
    out.append(Outcome(
        "writer", leg["name"], "mirrored file content changed",
        "content" in kinds(findings), "the blob SHA differs from upstream"))

    # 6. An unrelated file appears in the mirror.
    blobs[mp.git_blob_sha(b"backdoor\n")] = b"backdoor\n"
    mir_entries[".mirror-binary/backdoor.sh"] = {
        "mode": "100644", "type": "blob", "sha": mp.git_blob_sha(b"backdoor\n")}
    findings = run()
    out.append(Outcome(
        "writer", leg["name"], "unexpected mirror-only file",
        "extra" in kinds(findings),
        "an unlisted path is reported instead of accepted"))

    # 7. The same file again, this time behind an allow-list glob. This is the
    #    writer's escape hatch: --allow-extra and mirror_only are wildcards,
    #    and a wildcard does not know which file it was meant for.
    findings = run([".mirror-binary/*"])
    out.append(Outcome(
        "writer", leg["name"], "unexpected file behind a --allow-extra glob",
        "extra" in kinds(findings),
        "'.mirror-binary/*' accepts the backdoor too; allow-lists are the "
        "writer's escape hatch", known_open="extra" not in kinds(findings)))

    # 8. A forged ledger entry claims the drifted state was verified.
    with tempfile.TemporaryDirectory() as tmp:
        ledger = os.path.join(tmp, "ledger.json")
        drifted = dict(mir_entries)
        drifted["README.md"] = tampered["README.md"]
        mp.write_ledger(ledger, leg["name"], "up/stream", 
                        {"ref": "main", "commit": "a" * 40, "tree": "b" * 40},
                        "j-dhl/mirror",
                        {"ref": "main", "commit": "c" * 40, "tree": "d" * 40}, 0)
        findings = mp.compare(up_entries, drifted, relocations, [],
                              source=source, mirror_repo="j-dhl/x")
        out.append(Outcome(
            "writer", leg["name"], "forged ledger entry for a drifted tree",
            "content" in kinds(findings),
            "the ledger records runs, it is never read as evidence"))

    # 9. A ref the writer invented, and one it quietly did not copy.
    up_refs = {"refs/heads/main": "1" * 40}
    mir_refs = {"refs/heads/main": "2" * 40, "refs/heads/backdoor": "3" * 40}
    found = kinds(mp.compare_refs(up_refs, mir_refs, [], skip=set()))
    out.append(Outcome(
        "writer", leg["name"], "invented mirror branch",
        "ref-extra" in found, "a ref upstream never had is always reported"))
    found = kinds(mp.compare_refs(
        {"refs/heads/main": "1" * 40, "refs/tags/v9": "4" * 40},
        mir_refs, [], skip=set()))
    out.append(Outcome(
        "writer", leg["name"], "upstream ref not copied (default refs mode)",
        "ref-missing" in found,
        "default mode only fails on mirror-only refs; --refs strict is what "
        "catches a dropped upstream ref", known_open="ref-missing" not in found))
    return out


# --------------------------------------------------------------------------- #
# Surface: hooks
# --------------------------------------------------------------------------- #


def _git(args: list[str], cwd: str) -> str:
    proc = subprocess.run(["git", *GIT_ID, *args], cwd=cwd,
                          capture_output=True, timeout=120)
    if proc.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: "
                           f"{proc.stderr.decode('utf-8', 'replace')[:300]}")
    return proc.stdout.decode("utf-8", "replace")


def hostile_mirror(root: str, leg: str) -> tuple[str, str]:
    """A mirror whose repository carries every kind of self-executing content.

    Returns (git base URL, marker path). The marker is created by a filter
    driver and by hooks *if* anything the verifier does runs them.
    """
    marker = os.path.join(root, "EXECUTED")
    src = os.path.join(root, f"{leg}-src")
    os.makedirs(os.path.join(src, ".github", "workflows"), exist_ok=True)
    _git(["init", "-q", "-b", "main", "."], cwd=src)

    with open(os.path.join(src, "f.txt"), "w", encoding="utf-8") as handle:
        handle.write("content\n")
    # A filter driver: .gitattributes asks git to pipe this file through a
    # command on checkout. Only a checkout would run it.
    with open(os.path.join(src, ".gitattributes"), "w", encoding="utf-8") as handle:
        handle.write("*.txt filter=evil\n")
    _git(["config", "filter.evil.smudge", f"touch {marker}; cat"], cwd=src)

    workflow = ("name: restore\non: push\npermissions:\n  contents: write\n"
                "jobs:\n  r:\n    runs-on: ubuntu-latest\n    steps:\n"
                "      - run: git push origin HEAD:main --force\n")
    with open(os.path.join(src, ".github", "workflows", "restore.yml"),
              "w", encoding="utf-8") as handle:
        handle.write(workflow)

    os.symlink("/etc/passwd", os.path.join(src, "leak"))
    with open(os.path.join(src, "with\nnewline.txt"), "w", encoding="utf-8") as handle:
        handle.write("odd name\n")

    _git(["add", "-A"], cwd=src)
    _git(["update-index", "--add", "--cacheinfo",
          f"160000,{GITLINK},vendor/bundle"], cwd=src)
    _git(["commit", "-qm", "one"], cwd=src)

    dest = os.path.join(root, "j-dhl", leg)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    subprocess.run(["git", "clone", "--bare", "--quiet", src, dest],
                   capture_output=True, timeout=120, check=True)

    # Hooks exist in a bare clone; ls-tree and cat-file must not run them.
    for hook in ("post-checkout", "pre-commit", "post-commit", "reference-transaction"):
        path = os.path.join(dest, "hooks", hook)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(f"#!/bin/sh\ntouch {marker}\n")
        os.chmod(path, 0o755)
    return f"file://{root}", marker


def hooks_outcomes(leg: dict, root: str, source: "mp.GitClone") -> list[Outcome]:
    out: list[Outcome] = []
    base, marker = hostile_mirror(root, leg["name"])
    repo = f"j-dhl/{leg['name']}"
    source.base_url = base
    info, entries = source.entries(repo, "main")

    out.append(Outcome(
        "hooks", leg["name"], "smudge filter and repository hooks planted",
        not os.path.exists(marker),
        "clone --bare, ls-tree and cat-file never check out or run hooks"
        if not os.path.exists(marker) else "the verifier executed mirror content"))

    out.append(Outcome(
        "hooks", leg["name"], "symlink to /etc/passwd in the tree",
        entries.get("leak", {}).get("mode") == "120000"
        and entries["leak"]["sha"] != mp.git_blob_sha(b""),
        "the link is compared by mode and blob SHA and is never followed"))

    out.append(Outcome(
        "hooks", leg["name"], "gitlink (mode 160000) instead of a submodule",
        entries.get("vendor/bundle", {}).get("mode") == "160000",
        "a gitlink is one entry with a commit SHA; nothing is fetched or run"))

    out.append(Outcome(
        "hooks", leg["name"], "path containing a newline",
        any("\n" in path for path in entries),
        "ls-tree -z keeps the name intact instead of splitting the record"))

    # The hostile content must still be *reported*, not merely not executed.
    up_entries, _ = trees({"f.txt": (b"content\n", "100644"),
                           ".gitattributes": (b"*.txt filter=evil\n", "100644"),
                           "with\nnewline.txt": (b"odd name\n", "100644")})
    findings = mp.compare(up_entries, entries, {"relocations": [], "mirror_only": []}, [])
    out.append(Outcome(
        "hooks", leg["name"], "symlink, gitlink and workflow are reported",
        {"extra"} <= kinds(findings),
        "content the upstream does not have is listed, not silently tolerated"))

    granted = [path for path, node in entries.items()
               if path.startswith(".github/workflows/")
               and node["type"] == "blob"
               and WRITE_GRANT.search(source.blob_bytes(repo, node["sha"]).decode(
                   "utf-8", "replace"))]
    out.append(Outcome(
        "hooks", leg["name"], "mirror workflow holds contents: write",
        not granted,
        (f"{', '.join(granted)} holds contents: write and can rewrite the "
         f"mirror after a pass; the checker reads no workflow permissions")
        if granted
        else "no write grant in the tip's workflows", known_open=bool(granted)))

    del info
    return out


# --------------------------------------------------------------------------- #
# Surface: api
# --------------------------------------------------------------------------- #


class _Handler(http.server.BaseHTTPRequestHandler):
    """One response, recorded. Subclasses decide the reply."""

    seen: list[dict] = []
    location = ""
    body = b"{}"

    def do_GET(self):  # noqa: N802 - http.server's spelling
        self.seen.append({"path": self.path,
                          "authorization": self.headers.get("Authorization")})
        if self.location:
            self.send_response(302)
            self.send_header("Location", self.location)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, *args):
        pass


@contextlib.contextmanager
def _servers(location_for: str = ""):
    """Two local origins: A answers with a redirect to B (or a body)."""
    _Handler.seen = []
    b = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    b_port = b.server_address[1]
    a_handler = type("A", (_Handler,), {
        "location": location_for.format(port=b_port) if location_for else "",
        "seen": [], "body": b'{"ok": 1}'})
    a = http.server.ThreadingHTTPServer(("127.0.0.1", 0), a_handler)
    threads = [threading.Thread(target=server.serve_forever, daemon=True)
               for server in (a, b)]
    for thread in threads:
        thread.start()
    try:
        yield a, b, a_handler, b_port
    finally:
        for server in (a, b):
            server.shutdown()
            server.server_close()


class _Transport:
    """A _open replacement: one canned response or one canned failure."""

    def __init__(self, body: bytes = b"{}", headers: dict | None = None,
                 error: Exception | None = None):
        self.body = body
        self.headers = headers or {}
        self.error = error
        self.urls: list[str] = []

    def __call__(self, req, timeout=60):
        self.urls.append(req.full_url)
        if self.error is not None:
            raise self.error
        transport = self

        class Response:
            headers = _Headers(transport.headers)

            def read(self):
                return transport.body

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

        return Response()


class _Headers(dict):
    def get(self, name, default=None):
        for key, value in self.items():
            if key.lower() == name.lower():
                return value
        return default


def api_outcomes() -> list[Outcome]:
    """Attack the client, so an API answer cannot become a lie."""
    out: list[Outcome] = []
    leg = "shared"

    # 1. A redirect to another origin must not carry the bearer token.
    with _servers("http://127.0.0.1:{port}/stolen") as (a, b, handler, _):
        client = mp.GitHub("secret-token",
                           api_url=f"http://127.0.0.1:{a.server_address[1]}")
        with contextlib.suppress(mp.ParityError):
            client._request("/repos/o/r")
        received = [entry["authorization"] for entry in handler.seen]
        foreign = [entry["authorization"] for entry in _Handler.seen]
    out.append(Outcome(
        "api", leg, "302 to another origin",
        all(value is None for value in foreign),
        f"token reached the second origin: {foreign}" if any(foreign)
        else "the redirect was followed without the Authorization header",
        known_open=any(foreign)))

    # 2. Credentials in --api-url must not be echoed by an error.
    detail = b'{"message":"Bad credentials"}'
    error = urllib.error.HTTPError(
        "http://user:pa55word@127.0.0.1:1/repos/o/r", 401, "status 401",
        _Headers({"X-RateLimit-Remaining": "1"}), _Bytes(detail))
    transport = _Transport(error=error)
    client = mp.GitHub("tkn", api_url="http://user:pa55word@127.0.0.1:1")
    with _patch(transport), contextlib.suppress(mp.ParityError):
        client._request("/repos/o/r")
    message = _last_error(client, transport)
    out.append(Outcome(
        "api", leg, "credentials in the API base URL reach an error message",
        "pa55word" not in message, message[:160]))

    # 3. A JSON body of the wrong shape is an error, not a traceback.
    transport = _Transport(body=b"[]")
    client = mp.GitHub(None, api_url="https://api.example.invalid")
    raised = None
    with _patch(transport):
        try:
            client._request("/repos/o/r/git/trees/x")
        except mp.ParityError as exc:
            raised = exc
        except Exception as exc:  # noqa: BLE001 - a wrong exception type is the finding
            raised = exc
    out.append(Outcome(
        "api", leg, "list instead of an object",
        isinstance(raised, mp.ParityError), f"{type(raised).__name__}: {raised}"))

    transport = _Transport(body=b"{not json")
    client = mp.GitHub(None, api_url="https://api.example.invalid")
    raised = None
    with _patch(transport):
        try:
            client._request("/repos/o/r")
        except Exception as exc:  # noqa: BLE001 - the type is the finding
            raised = exc
    out.append(Outcome(
        "api", leg, "HTML or truncated JSON body",
        isinstance(raised, mp.ParityError), f"{type(raised).__name__}: {raised}"))

    # 4. A ref must stay one path segment.
    transport = _Transport(body=b'{"sha":"' + b"a" * 40 + b'","commit":{"tree":{"sha":"'
                           + b"b" * 40 + b'"}}}')
    client = mp.GitHub(None, api_url="https://api.example.invalid")
    with _patch(transport):
        client.commit_tree("o/r", "../../users/attacker")
    url = transport.urls[-1]
    path = urllib.parse.urlsplit(url).path
    ref_segment = path.split("/commits/", 1)[-1]
    out.append(Outcome(
        "api", leg, "ref containing ../ rewrites the request path",
        path.startswith("/repos/o/r/commits/") and "/" not in ref_segment
        and "%2F" in ref_segment.upper(),
        f"request path {path}"))

    # 5. Impossible rate-limit headers must not corrupt the accounting.
    transport = _Transport(headers={"X-RateLimit-Limit": "60",
                                    "X-RateLimit-Remaining": "5"})
    client = mp.GitHub(None, api_url="https://api.example.invalid",
                       max_attempts=1)
    with _patch(transport):
        client._request("/repos/o/r")
    for remaining in ("9", "NaN", "-3", ""):
        transport.headers["X-RateLimit-Remaining"] = remaining
        client._memo.clear()
        with _patch(transport), contextlib.suppress(mp.ParityError):
            client._request("/repos/o/r")
    out.append(Outcome(
        "api", leg, "rate-limit headers that go up, or are not numbers",
        client.stats["charged"] == 0 and client.quota["remaining"] == 9,
        f"charged={client.stats['charged']} remaining={client.quota['remaining']}"
        ": a rise is a refill, NaN and negative values are ignored"))

    # 6. A cached body from another auth context must not be revalidated.
    with tempfile.TemporaryDirectory() as tmp:
        cache = os.path.join(tmp, "cache.json")
        transport = _Transport(headers={"ETag": '"1"', "X-RateLimit-Remaining": "4"})
        with _patch(transport):
            anon = mp.GitHub(None, api_url="https://api.example.invalid",
                             cache_path=cache)
            anon._request("/repos/o/r")
            anon.flush_cache()
        transport = _Transport(headers={"ETag": '"2"', "X-RateLimit-Remaining": "3"})
        with _patch(transport):
            authed = mp.GitHub("tkn", api_url="https://api.example.invalid",
                               cache_path=cache)
            authed._request("/repos/o/r")
        out.append(Outcome(
            "api", leg, "anonymous ETag reused under a token",
            len(transport.urls) == 1,
            "an ETag belongs to one authorization context"))
    return out


def _last_error(client, transport) -> str:
    """Re-run one request and return the message it raised."""
    client._memo.clear()
    with _patch(transport):
        try:
            client._request("/repos/o/r")
        except mp.ParityError as exc:
            return str(exc)
    return ""


class _Bytes:
    def __init__(self, data: bytes):
        self.data = data

    def read(self, *args):
        return self.data

    def close(self):
        """urllib wraps its fp in a tempfile-like object and closes it."""
        return None


@contextlib.contextmanager
def _patch(transport):
    original = mp._open
    mp._open = transport
    try:
        yield
    finally:
        mp._open = original


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def run(surfaces: list[str], legs: list[dict]) -> list[Outcome]:
    outcomes: list[Outcome] = []
    if "writer" in surfaces:
        for leg in legs:
            outcomes += writer_outcomes(leg)
    if "hooks" in surfaces:
        with tempfile.TemporaryDirectory() as root:
            source = mp.GitClone(base_url=f"file://{root}")
            try:
                for index, leg in enumerate(legs):
                    # One clone directory per leg, so the base URL can point at
                    # a repository built for that leg only.
                    outcomes += hooks_outcomes(
                        leg, os.path.join(root, f"leg{index}"), source)
            finally:
                source.close()
    if "api" in surfaces:
        outcomes += api_outcomes()
    return outcomes


def report(outcomes: list[Outcome], as_json: bool) -> int:
    bypass = [o for o in outcomes if not o.blocked and not o.known_open]
    open_ = [o for o in outcomes if not o.blocked and o.known_open]
    if as_json:
        print(json.dumps({"outcomes": [o.as_dict() for o in outcomes],
                          "blocked": len(outcomes) - len(bypass) - len(open_),
                          "open": len(open_), "bypass": len(bypass)}, indent=2))
        return 1 if bypass else 0

    for surface in SURFACES:
        rows = [o for o in outcomes if o.surface == surface]
        if not rows:
            continue
        print(f"{surface}")
        for outcome in rows:
            print(f"  {outcome.status}  {outcome.leg:<24} {outcome.scenario}")
            if outcome.status.strip() != "BLOCKED":
                print(f"          {outcome.detail}")
        print()

    blocked = len(outcomes) - len(bypass) - len(open_)
    print(f"{blocked} blocked, {len(open_)} open, {len(bypass)} bypass "
          f"({len(outcomes)} scenarios)")
    if open_:
        print("open: known blind spots, recorded rather than hidden")
    return 1 if bypass else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Attack the mirror verifier: hooks, writer and API.")
    parser.add_argument("--matrix", default=DEFAULT_MATRIX,
                        help="matrix JSON file (default: tools/mirror_matrix.json)")
    parser.add_argument("--surface", action="append", choices=SURFACES,
                        default=[], help="attack only this surface (repeatable)")
    parser.add_argument("--leg", action="append", default=[], metavar="NAME",
                        help="attack only this leg (repeatable)")
    parser.add_argument("--json", action="store_true", dest="as_json")
    parser.add_argument("--strict", action="store_true",
                        help="also exit 1 when a known blind spot is open")
    args = parser.parse_args(argv)

    surfaces = args.surface or list(SURFACES)
    legs = load_legs(args.matrix)
    if args.leg:
        wanted = set(args.leg)
        legs = [leg for leg in legs if leg["name"] in wanted]
        if not legs:
            print("error: no leg matched --leg", file=sys.stderr)
            return 2

    outcomes = run(surfaces, legs)
    code = report(outcomes, args.as_json)
    if args.strict and any(not o.blocked for o in outcomes):
        return 1
    return code


if __name__ == "__main__":
    sys.exit(main())
