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

Both sides can also be read with git alone, which spends no API quota:

    python tools/mirror_parity.py --backend git \
        --upstream daynis-olman/virtual-environments@main \
        --mirror j-dhl/virtual-environments@main \
        --relocations tools/relocations.virtual-environments.json

The git backend clones each repository anonymously and lists it with
`git ls-tree`, so it needs no token and no request budget; it can only read
public repositories. --backend auto (the default) tries git first and falls
back to the REST API, which is what private mirrors need.

Because the anonymous REST budget is 60 requests per hour and one pass over
five repositories spends almost all of it, the API path reports the primary
rate limit it observed:

    quota     budget 12/60  resets 04:00:00Z (in 12m)  48 charged

--cache PATH revalidates responses with If-None-Match instead of downloading
them again. GitHub does not charge for a 304 only when the request carried an
Authorization header, so the cache makes repeat passes nearly free under a
token and merely saves bandwidth without one; the 'charged not-modified'
count reports exactly that difference rather than assuming it away.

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
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_API = "https://api.github.com"
# Statuses worth retrying: transient server errors and throttling.
RETRYABLE_STATUS = {429, 500, 502, 503, 504}
# Bumped when the on-disk cache layout changes, so an old file is ignored
# rather than misread.
CACHE_VERSION = 1
# A tree response for a large repository is a few hundred kilobytes; keep the
# cache bounded by dropping the least recently written entries.
CACHE_MAX_ENTRIES = 500


class ParityError(Exception):
    """Fatal problem: bad input, authentication failure or unreachable API."""


def _origin(url: str) -> tuple[str, str, int | None]:
    """(scheme, host, port) of a URL, with the default port made explicit."""
    parts = urllib.parse.urlsplit(url)
    scheme = (parts.scheme or "").lower()
    host = (parts.hostname or "").lower()
    return scheme, host, parts.port or {"http": 80, "https": 443}.get(scheme)


def _redact_url(url: str) -> str:
    """Hide any userinfo in a URL before it reaches a log or an error message."""
    parts = urllib.parse.urlsplit(url)
    if not parts.username and not parts.password:
        return url
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urllib.parse.urlunsplit((parts.scheme, f"***@{host}", parts.path,
                                    parts.query, parts.fragment))


class _SameOriginRedirect(urllib.request.HTTPRedirectHandler):
    """Follow redirects, but never forward the credential to another origin.

    urllib copies every request header onto the redirected request, so a
    response that points at another host would otherwise hand it the bearer
    token. GitHub does not need a cross-origin hop for the endpoints used here,
    and a 404 from a stripped retry is the right answer to a redirect that
    asks for one.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _origin(new.full_url) != _origin(req.full_url):
            new.remove_header("Authorization")
        return new


_OPENER: urllib.request.OpenerDirector | None = None


def _opener() -> urllib.request.OpenerDirector:
    global _OPENER
    if _OPENER is None:
        _OPENER = urllib.request.build_opener(_SameOriginRedirect())
    return _OPENER


def _open(req: urllib.request.Request, timeout: float = 60):
    """The one transport seam, so a test can answer a request without a socket."""
    return _opener().open(req, timeout=timeout)


# --------------------------------------------------------------------------- #
# GitHub access
# --------------------------------------------------------------------------- #


def _load_cache(path: str | None) -> dict:
    """Return {'entries': {...}, 'quota': {...}} from path, or empty defaults."""
    empty = {"entries": {}, "quota": {}}
    if not path:
        return empty
    try:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return empty
    if not isinstance(loaded, dict) or loaded.get("version") != CACHE_VERSION:
        return empty
    entries = loaded.get("entries")
    quota = loaded.get("quota")
    return {"entries": entries if isinstance(entries, dict) else {},
            "quota": quota if isinstance(quota, dict) else {}}


def _human_gap(when: int | None) -> str:
    """'in 12m04s' for a UTC epoch second, '' when unknown."""
    if not when:
        return ""
    seconds = max(0, int(when - time.time()))
    if seconds < 90:
        return f"in {seconds}s"
    return f"in {seconds // 60}m{seconds % 60:02d}s"


def anonymous_304_note(api: dict | None, token: str | None) -> str | None:
    """Warn when revalidations were charged for want of an Authorization header.

    GitHub makes a 304 free only when the request was authenticated, so with no
    token the cache saves bandwidth and nothing else. Saying so is the point:
    the same pass costs nothing to repeat once a token is present.
    """
    if not api or token:
        return None
    spent = (api.get("stats") or {}).get("charged_not_modified") or 0
    if not spent:
        return None
    return (f"note: {spent} revalidated response(s) were charged because no token "
            f"was sent; the same 304s are free with GITHUB_TOKEN")


def quota_line(api: dict) -> str | None:
    """Describe an observed rate-limit budget, or None when never reported."""
    quota = api.get("quota") or {}
    stats = api.get("stats") or {}
    remaining = quota.get("remaining")
    if remaining is None:
        return None
    parts = [f"budget {remaining}/{quota['limit']}" if quota.get("limit")
             else f"budget {remaining} left"]
    reset = quota.get("reset")
    if reset:
        clock = datetime.fromtimestamp(reset, timezone.utc).strftime("%H:%M:%SZ")
        parts.append(f"resets {clock} ({_human_gap(reset)})")
    if stats.get("charged"):
        parts.append(f"{stats['charged']} charged")
    if stats.get("not_modified"):
        parts.append(f"{stats['not_modified']} not-modified")
    if stats.get("charged_not_modified"):
        parts.append(f"{stats['charged_not_modified']} of those 304s charged "
                     f"(anon budget)")
    return "  ".join(parts)


class GitHub:
    def __init__(self, token: str | None, api_url: str = DEFAULT_API,
                 max_attempts: int = 4, base_delay: float = 0.5,
                 max_delay: float = 8.0, cache_path: str | None = None):
        self.token = token
        self.api_url = api_url.rstrip("/")
        self.max_attempts = max(1, max_attempts)
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.cache_path = cache_path
        loaded = _load_cache(cache_path)
        self._cache = loaded["entries"]
        self._cache_dirty = False
        # One read per URL per process: a pass asks for the same tree twice
        # only when the two sides share a tree, and that should cost nothing.
        self._memo: dict[str, dict] = {}
        self.quota: dict[str, int | None] = {"limit": None, "remaining": None,
                                            "reset": None}
        saved = loaded["quota"]
        # Carry the last observed budget across runs while its window is still
        # open. Without it every pass would have no baseline and report
        # "0 charged" however much it spent; a window that already reset in the
        # past is dropped, because the budget was refilled since.
        if (isinstance(saved.get("remaining"), int)
                and (saved.get("reset") or 0) > time.time()):
            self.quota["limit"] = saved.get("limit")
            self.quota["remaining"] = saved["remaining"]
            self.quota["reset"] = saved.get("reset")
        self._saved_quota = dict(self.quota)
        self.stats: dict[str, int] = {"requests": 0, "not_modified": 0,
                                      "charged": 0, "charged_not_modified": 0,
                                      "memo": 0}

    def _budget_hint(self, headers) -> str:
        """Explain an exhausted primary limit, including when it comes back."""
        reset: int | None = None
        if headers is not None:
            try:
                reset = int(headers.get("X-RateLimit-Reset") or 0) or None
            except (TypeError, ValueError):
                reset = None
        when = ""
        if reset:
            clock = datetime.fromtimestamp(reset, timezone.utc).strftime("%H:%M:%SZ")
            when = f", resets at {clock} ({_human_gap(reset)})"
        if self.token:
            return (f"API rate limit exhausted: the authenticated budget of 5,000 "
                    f"per hour is spent{when}")
        return (f"API rate limit exhausted: the unauthenticated budget is 60 per "
                f"hour per IP and it is spent{when}; set GITHUB_TOKEN for 5,000 "
                f"per hour, or use --backend git, which spends no quota")

    def _record_quota(self, headers, status: int) -> None:
        """Track the primary rate limit from one response.

        'charged' is the drop in x-ratelimit-remaining between two responses,
        which is the only honest way to know what a pass cost: an
        unauthenticated 304 still decrements it, so a 304 that spends budget is
        counted separately instead of being assumed free.
        """
        if headers is None:
            return

        def number(name: str) -> int | None:
            value = headers.get(name)
            try:
                return int(value) if value is not None else None
            except (TypeError, ValueError):
                return None

        limit, remaining, reset = (number("X-RateLimit-Limit"),
                                   number("X-RateLimit-Remaining"),
                                   number("X-RateLimit-Reset"))
        if limit is not None:
            self.quota["limit"] = limit
        if reset is not None:
            self.quota["reset"] = reset
        # A header that goes up, or below zero, or beyond the limit, is not a
        # measurement: treating it as one would invent a budget drop that never
        # happened. Only a plausible value is recorded.
        if remaining is None or remaining < 0:
            return
        if limit is not None and remaining > limit:
            return
        previous = self.quota["remaining"]
        self.quota["remaining"] = remaining
        if previous is not None and previous > remaining:
            spent = previous - remaining
            self.stats["charged"] += spent
            if status == 304 and not self.token:
                self.stats["charged_not_modified"] += spent

    def _cache_key(self, path: str) -> str:
        """Cache key for a request path.

        An ETag belongs to one authorization context, so a body fetched with a
        token is never revalidated anonymously: GitHub would answer 404 for a
        private resource rather than 304, and the cached body would look like a
        fresh read.
        """
        return f"{self.api_url}|{'auth' if self.token else 'anon'}|{path}"

    def _remember(self, key: str, etag: str | None, body) -> None:
        if not self.cache_path or not etag:
            return
        self._cache[key] = {"etag": etag, "body": body, "at": _now_iso()}
        self._cache_dirty = True
        if len(self._cache) > CACHE_MAX_ENTRIES:
            oldest = sorted(self._cache, key=lambda k: str(self._cache[k].get("at", "")))
            for stale in oldest[:len(self._cache) - CACHE_MAX_ENTRIES]:
                self._cache.pop(stale, None)

    def flush_cache(self) -> None:
        """Write the cache if anything was learned, and only then."""
        if not self.cache_path:
            return
        if not self._cache_dirty and self.quota == self._saved_quota:
            return
        try:
            _save_json(self.cache_path, {"version": CACHE_VERSION,
                                         "entries": self._cache,
                                         "quota": self.quota})
        except OSError as exc:
            print(f"warning: cannot write cache {self.cache_path}: {exc}",
                  file=sys.stderr)
        else:
            self._cache_dirty = False
            self._saved_quota = dict(self.quota)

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
        cached = self._memo.get(path)
        if cached is not None:
            self.stats["memo"] += 1
            return cached
        body = self._fetch(path)
        self._memo[path] = body
        return body

    def _fetch(self, path: str) -> dict:
        url = f"{self.api_url}{path}"
        shown = _redact_url(url)
        key = self._cache_key(path)
        entry = self._cache.get(key)
        etag = entry.get("etag") if isinstance(entry, dict) else None
        attempt = 0
        while True:
            attempt += 1
            self.stats["requests"] += 1
            req = urllib.request.Request(url)
            req.add_header("Accept", "application/vnd.github+json")
            req.add_header("User-Agent", "mirror-parity")
            if self.token:
                req.add_header("Authorization", f"Bearer {self.token}")
            if etag:
                req.add_header("If-None-Match", etag)
            try:
                with _open(req, timeout=60) as resp:
                    try:
                        payload = json.loads(resp.read().decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise ParityError(
                            f"response body from {shown} is not JSON: {exc}") from exc
                    if not isinstance(payload, dict):
                        # Every endpoint used here returns an object. A list or a
                        # scalar would blow up later as an AttributeError.
                        raise ParityError(
                            f"unexpected JSON from {shown}: expected an object, "
                            f"got {type(payload).__name__}")
                    self._record_quota(resp.headers, 200)
                    self._remember(key, resp.headers.get("ETag"), payload)
                    return payload
            except urllib.error.HTTPError as exc:
                if exc.code == 304:
                    # Not retryable: the body is either cached or unknown.
                    self._record_quota(exc.headers, 304)
                    if isinstance(entry, dict) and "body" in entry:
                        self.stats["not_modified"] += 1
                        return entry["body"]
                    raise ParityError(
                        f"HTTP 304 for {shown} but nothing is cached for it; "
                        f"delete {self.cache_path} and retry") from exc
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
                        f"HTTP 401 for {shown}: bad credentials; the token is invalid, "
                        f"expired or has no access: {detail}") from exc
                if exc.code == 403:
                    if rate_limited:
                        raise ParityError(f"HTTP 403 for {shown}: "
                                          f"{self._budget_hint(exc.headers)}") from exc
                    raise ParityError(f"HTTP 403 for {shown}: {detail}") from exc
                if exc.code == 404:
                    if self.token:
                        hint = ("repository, ref or path not found (a token is set, so "
                                "check it can read this repository)")
                    else:
                        hint = ("repository, ref or path not found; private "
                                "repositories need GITHUB_TOKEN, set it in the "
                                "environment or pass --token-env")
                    raise ParityError(f"HTTP 404 for {shown}: {hint}") from exc
                raise ParityError(f"HTTP {exc.code} for {shown}: {detail}") from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < self.max_attempts:
                    delay = self._retry_delay(None, attempt)
                    if delay is not None:
                        time.sleep(delay)
                        continue
                reason = getattr(exc, "reason", exc)
                raise ParityError(f"cannot reach {shown}: {reason}") from exc

    def default_branch(self, repo: str) -> str:
        owner, name = _split_repo(repo)
        return self._request(f"/repos/{owner}/{name}")["default_branch"]

    def commit_tree(self, repo: str, ref: str) -> tuple[str, str]:
        """Return (commit_sha, root_tree_sha) for a branch, tag or commit."""
        owner, name = _split_repo(repo)
        # safe="" is deliberate: a ref with a slash or ".." must be encoded into
        # one path segment, not allowed to rewrite the request path.
        data = self._request(
            f"/repos/{owner}/{name}/commits/{urllib.parse.quote(ref, safe='')}")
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

    def entries(self, repo: str, ref: str | None) -> tuple[dict, dict]:
        """Return (info, entries); the same shape GitClone.entries produces."""
        return list_entries(self, repo, ref)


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


class GitClone:
    """Read a public repository with git alone, spending no API quota.

    `git clone --bare` plus `git ls-tree -r -t` yields what the tree API
    yields: the same paths, modes, blob SHAs and root tree SHA. Blob contents
    for relocated files come out of the clone itself, so a pass makes no REST
    requests at all.

    git is never handed a credential and prompts are disabled, so a private
    repository fails immediately with the pointer to --backend api. The clone
    is full rather than blob-filtered because the ref under test may be any
    commit, and one download beats a lazy fetch per blob at these sizes.

    It exposes the same entries/blob_bytes surface as the GitHub client, so one
    comparison path serves both backends.
    """

    def __init__(self, base_url: str = "https://github.com",
                 timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._dir = tempfile.mkdtemp(prefix="mirror-parity-")
        self._clones: dict[str, str] = {}

    def close(self) -> None:
        shutil.rmtree(self._dir, ignore_errors=True)

    def _run(self, args: list[str], cwd: str | None = None) -> bytes:
        env = dict(os.environ)
        env["GIT_TERMINAL_PROMPT"] = "0"
        env["GIT_CONFIG_NOSYSTEM"] = "1"
        try:
            proc = subprocess.run(["git", *args], cwd=cwd, env=env,
                                  capture_output=True, timeout=self.timeout)
        except FileNotFoundError as exc:
            raise ParityError(f"cannot run git: {exc}") from exc
        except subprocess.TimeoutExpired as exc:
            raise ParityError(
                f"git {args[0]} timed out after {self.timeout:g}s") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout).decode("utf-8", "replace").strip()
            raise ParityError(f"git {args[0]} failed ({proc.returncode}): {detail[:300]}")
        return proc.stdout

    def _clone(self, repo: str) -> str:
        cached = self._clones.get(repo)
        if cached is not None:
            return cached
        owner, name = _split_repo(repo)
        url = f"{self.base_url}/{owner}/{name}"
        dest = os.path.join(self._dir, f"{owner}-{name}.git")
        try:
            self._run(["clone", "--bare", "--quiet", url, dest])
        except ParityError as exc:
            raise ParityError(
                f"cannot clone {url} anonymously: {exc}. Only public repositories "
                f"can be read this way; for a private one use --backend api with "
                f"GITHUB_TOKEN set.") from exc
        self._clones[repo] = dest
        return dest

    def _rev(self, path: str, ref: str, kind: str) -> str:
        return self._run(["rev-parse", "--verify", f"{ref}^{{{kind}}}"],
                         cwd=path).decode().strip()

    def default_branch(self, repo: str) -> str:
        path = self._clone(repo)
        return self._run(["symbolic-ref", "--short", "HEAD"],
                         cwd=path).decode().strip()

    def refs(self, repo: str) -> dict[str, str]:
        """Return {full ref name: commit} for branches and tags, without cloning.

        `git ls-remote` answers straight from the remote, so listing refs costs
        one connection and no REST request. Peeled annotated-tag entries
        ('refs/tags/v1^{}') are the tag's target object, not a ref of their own.
        """
        owner, name = _split_repo(repo)
        url = f"{self.base_url}/{owner}/{name}"
        refs: dict[str, str] = {}
        for line in self._run(["ls-remote", "--heads", "--tags", url]).decode().splitlines():
            sha, _, ref = line.partition("\t")
            if ref.startswith(("refs/heads/", "refs/tags/")) and not ref.endswith("^{}"):
                refs[ref] = sha
        return refs

    def entries(self, repo: str, ref: str | None) -> tuple[dict, dict]:
        """Return (info, entries), the same shapes list_entries produces."""
        path = self._clone(repo)
        if ref is None:
            ref = self.default_branch(repo)
        commit = self._rev(path, ref, "commit")
        tree = self._rev(path, ref, "tree")

        entries: dict[str, dict] = {}
        listing = self._run(["ls-tree", "-r", "-t", "-z", ref], cwd=path)
        for record in listing.split(b"\0"):
            if not record:
                continue
            meta, _, name = record.partition(b"\t")
            mode, kind, sha = meta.split()
            entries[name.decode("utf-8", "surrogateescape")] = {
                "mode": mode.decode(),
                "type": kind.decode(),
                "sha": sha.decode(),
            }

        info = {"repo": repo, "ref": ref, "commit": commit, "tree": tree,
                "entries": len(entries), "truncated": False}
        return info, entries

    def blob_bytes(self, repo: str, blob_sha: str) -> bytes:
        return self._run(["cat-file", "blob", blob_sha], cwd=self._clone(repo))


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


def decode_parts(source, repo: str, parts: list[dict], encoding: str) -> bytes:
    raw = b"".join(source.blob_bytes(repo, part["sha"]) for part in parts)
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
            source=None, mirror_repo: str | None = None) -> list[dict]:
    """Compare two entry maps. `source` supplies blob bytes for relocated parts
    and may be either backend: GitHub or GitClone."""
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
        if source is None or mirror_repo is None:
            continue
        try:
            data = decode_parts(source, mirror_repo, parts, spec["encoding"])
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


def pinned_ref_names(*refs: str | None) -> set[str]:
    """Full ref names a leg's pinned refs could have.

    The matrix pairs one upstream ref with one mirror ref, and they are allowed
    to be named differently ('master' mirrored to 'main'). Their content is
    already compared, so their names must not also be compared, or every
    renamed branch would read as a stray.
    """
    return {f"refs/{kind}/{ref}" for ref in refs if ref
            for kind in ("heads", "tags")}


def compare_refs(upstream: dict, mirror: dict, allow: list[str],
                 strict: bool = False, skip: set[str] | None = None) -> list[dict]:
    """Compare branch and tag *names* between the two repositories.

    Commits are not compared: a mirror's history is rewritten by construction,
    so identical trees sit under different commit SHAs. Only the names can say
    whether a ref was invented or dropped.

    A ref the mirror has and upstream does not is always reported, because
    nothing upstream justifies it. An upstream ref the mirror lacks is only a
    finding in strict mode: these mirrors copy one pinned ref, so treating every
    upstream tag as a gap would report hundreds of standing differences and
    drown the real ones.
    """
    skip = skip or set()

    def allowed(ref: str) -> bool:
        return ref in skip or any(fnmatch.fnmatchcase(ref, p) for p in allow)

    findings: list[dict] = []
    for ref in sorted(set(upstream) | set(mirror)):
        here, there = upstream.get(ref), mirror.get(ref)
        if here is None and there is not None and not allowed(ref):
            findings.append({"kind": "ref-extra", "path": ref,
                             "upstream": None, "mirror": {"sha": there}})
        elif there is None and here is not None and strict and not allowed(ref):
            findings.append({"kind": "ref-missing", "path": ref,
                             "upstream": {"sha": here}, "mirror": None})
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
    "ref-extra": "REF-EXTRA ",
    "ref-missing": "REF-GONE  ",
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


# Fields that make up a recorded verification. Timestamps are deliberately
# absent: 'state_changed_at' says when this state first appeared, not what it
# is, so re-checking an unchanged leg must not rewrite the tracked file.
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
    return (entry.get("result"), entry.get("relocations"), *sides)


def _now_iso() -> str:
    """Current UTC time, second precision, in the 'Z' form the ledger uses."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _load_legs(path: str) -> dict:
    """Return {'legs': {...}} from path, or a fresh one when unusable."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            loaded = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return {"legs": {}}
    if not isinstance(loaded, dict) or not isinstance(loaded.get("legs"), dict):
        return {"legs": {}}
    return loaded


def _save_json(path: str, data: dict) -> None:
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)


def write_ledger(path: str, key: str, up_repo: str, up_info: dict,
                 mir_repo: str, mir_info: dict, relocation_count: int) -> bool:
    """Record the state a passing leg was verified at.

    Only a parity result calls this, so a failing leg leaves the last good
    anchor in place. That is what lets a later run tell staleness (upstream
    moved, mirror did not) apart from real drift (the mirror moved under a
    fixed upstream).

    Returns whether the file was written. An entry whose state (commits, refs,
    trees, relocation count) is already what was just verified is left
    byte-for-byte alone, so a routine run does not churn the tracked ledger or
    move 'state_changed_at' without cause. When the state did change, the new
    timestamp is the moment that change was first seen.
    """
    entry = {
        "state_changed_at": _now_iso(),
        "result": "parity",
        "relocations": relocation_count,
        "upstream": {"repo": up_repo, "ref": up_info["ref"],
                     "commit": up_info["commit"], "tree": up_info["tree"]},
        "mirror": {"repo": mir_repo, "ref": mir_info["ref"],
                   "commit": mir_info["commit"], "tree": mir_info["tree"]},
        # Deliberately no "expected_tree": a relocated file's blobs are
        # mirror-side artifacts (base64/gzip payloads and how they were split),
        # so no mirror root tree can be derived from the upstream side. Storing
        # the mirror's own tree under that name would anchor nothing.
    }

    data = _load_legs(path)
    if ledger_state(data["legs"].get(key)) == ledger_state(entry):
        return False

    data["legs"][key] = entry
    _save_json(path, data)
    return True


def write_seen(path: str, key: str, up_info: dict, mir_info: dict) -> None:
    """Record that a leg was verified at parity just now.

    The other half of the timestamp. The tracked ledger says when the recorded
    state first appeared and must stay still while it holds; this file says
    when it was last confirmed, so frequent runs can report a precise last
    verification without rewriting the ledger on every pass.

    Unlike the ledger this is written on every passing leg, and it is not
    tracked: it describes the runs, not the repositories.
    """
    data = _load_legs(path)
    data["legs"][key] = {"last_seen": _now_iso(),
                         "upstream": up_info["commit"],
                         "mirror": mir_info["commit"]}
    _save_json(path, data)


def make_source(backend: str, args: argparse.Namespace, token: str):
    """Build one reader. Both expose entries() and blob_bytes()."""
    if backend == "git":
        return GitClone(args.git_url_base, timeout=args.clone_timeout)
    return GitHub(token or None, args.api_url,
                  max_attempts=args.max_attempts, base_delay=args.retry_delay,
                  cache_path=getattr(args, "cache", None))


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
    parser.add_argument("--cache", metavar="PATH",
                        help="revalidate responses from this cache file with "
                             "If-None-Match instead of downloading them again; "
                             "a 304 is free only when a token was sent")
    parser.add_argument("--backend", choices=("auto", "api", "git"), default="auto",
                        help="how to read the repositories: 'git' clones them "
                             "anonymously and spends no API quota, 'api' uses "
                             "the REST API, 'auto' tries git and falls back to "
                             "the API (default: auto)")
    parser.add_argument("--git-url-base", default="https://github.com",
                        help="base URL for anonymous clones "
                             "(default: https://github.com)")
    parser.add_argument("--clone-timeout", type=float, default=300.0,
                        help="seconds allowed per git command (default: 300)")
    parser.add_argument("--ledger",
                        help="record the verified state in this ledger file "
                             "when the leg passes and that state differs "
                             "from what is already recorded")
    parser.add_argument("--refs", choices=("none", "mirror", "strict"),
                        default="mirror",
                        help="compare branch and tag names as well as the pinned "
                             "ref: 'mirror' fails on refs the mirror has and "
                             "upstream does not, 'strict' also fails on upstream "
                             "refs the mirror lacks, 'none' skips (default: "
                             "mirror; needs the git backend)")
    parser.add_argument("--allow-ref", action="append", default=[], metavar="GLOB",
                        help="ref glob to accept as a known difference "
                             "(repeatable)")
    parser.add_argument("--ledger-key",
                        help="key to store under in the ledger "
                             "(default: the mirror repository name)")
    parser.add_argument("--seen",
                        help="record when this leg was last verified at parity "
                             "in this file, which stays outside the tracked "
                             "ledger and is written on every passing leg")
    args = parser.parse_args(argv)

    source = None
    ref_counts: dict[str, int] | None = None
    api_stats: dict | None = None
    try:
        token = os.environ.get(args.token_env, "") or os.environ.get("GH_TOKEN", "")
        up_repo, up_ref = parse_target(args.upstream)
        mir_repo, mir_ref = parse_target(args.mirror)
        relocations = load_relocations(args.relocations)

        # 'auto' is a fallback list, not a branch: read with git, and use the
        # API only if that fails. Both readers expose entries(), so the reading
        # below is written once.
        backends = ["git", "api"] if args.backend == "auto" else [args.backend]
        for backend in backends:
            try:
                source = make_source(backend, args, token)
                up_info, up_entries = source.entries(up_repo, up_ref)
                mir_info, mir_entries = source.entries(mir_repo, mir_ref)
                break
            except ParityError as exc:
                if backend == backends[-1]:
                    raise
                print(f"note: anonymous git read failed ({exc}); falling back "
                      f"to the API", file=sys.stderr)

        findings = compare(up_entries, mir_entries, relocations, args.allow_extra,
                           source=source, mirror_repo=mir_repo)

        if args.refs != "none":
            if backend != "git":
                # ls-remote is the whole trick: it reads refs with no token and
                # no request budget, which the REST fallback cannot promise.
                print("note: refs not compared, --refs needs the git backend",
                      file=sys.stderr)
            else:
                up_refs = source.refs(up_repo)
                mir_refs = source.refs(mir_repo)
                pinned = pinned_ref_names(up_info["ref"], mir_info["ref"])
                findings += compare_refs(up_refs, mir_refs, args.allow_ref,
                                         strict=args.refs == "strict",
                                         skip=pinned)
                ref_counts = {"upstream": len(up_refs), "mirror": len(mir_refs),
                              "upstream_only": len(set(up_refs) - set(mir_refs) - pinned)}
    except ParityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    finally:
        if isinstance(source, GitClone):
            source.close()
        elif isinstance(source, GitHub):
            source.flush_cache()
            api_stats = {"quota": dict(source.quota), "stats": dict(source.stats)}

    advice = anonymous_304_note(api_stats, token)
    if advice:
        print(advice, file=sys.stderr)

    summary: dict[str, int] = {}
    for finding in findings:
        summary[finding["kind"]] = summary.get(finding["kind"], 0) + 1

    if not findings and (args.ledger or args.seen):
        key = args.ledger_key or mir_repo.split("/")[-1]
        if args.ledger:
            try:
                write_ledger(args.ledger, key, up_repo, up_info, mir_repo, mir_info,
                             len(relocations["relocations"]))
            except OSError as exc:
                print(f"warning: cannot update ledger {args.ledger}: {exc}",
                      file=sys.stderr)
        if args.seen:
            try:
                write_seen(args.seen, key, up_info, mir_info)
            except OSError as exc:
                print(f"warning: cannot update {args.seen}: {exc}",
                      file=sys.stderr)

    if args.as_json:
        print(json.dumps({
            "backend": backend,
            "quota": api_stats,
            "advice": advice,
            "refs": ref_counts,
            "upstream": up_info,
            "mirror": mir_info,
            "relocations": len(relocations["relocations"]),
            "findings": findings,
            "summary": summary,
            "parity": not findings,
        }, indent=2))
    else:
        print(f"backend   {backend}"
              + ("  (anonymous git, no API requests)" if backend == "git" else ""))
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
        budget = quota_line(api_stats or {})
        if budget:
            print(f"quota     {budget}")
        if ref_counts:
            print(f"refs      upstream={ref_counts['upstream']} "
                  f"mirror={ref_counts['mirror']}  "
                  f"({ref_counts['upstream_only']} upstream-only not mirrored)")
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
