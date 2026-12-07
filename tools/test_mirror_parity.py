#!/usr/bin/env python3
"""Offline checks for mirror_parity: truncated-tree fallback and HTTP retries.

No network and no token. The client is stubbed so that
``tree(..., recursive=True)`` reports ``truncated: true`` together with a
partial payload. That forces ``list_entries`` to discard the response and
walk every directory with ``recursive=False``. The tests assert the walk
returns the complete entry set with the correct modes, and that it agrees
with the non-truncated recursive path. A second group stubs ``urlopen`` to
prove 429/5xx/network failures are retried while 404 is not.

Run with:
    python3 tools/test_mirror_parity.py
    python3 -m unittest discover -s tools -p 'test_*.py'
"""

from __future__ import annotations

import base64
import contextlib
import email.message
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mirror_parity as mp  # noqa: E402


def node(path: str, typ: str, mode: str, sha: str) -> dict:
    return {"path": path, "type": typ, "mode": mode, "sha": sha}


# Direct children per tree SHA. Includes nested directories, an executable,
# a symlink (mode 120000 carried on a blob) and a gitlink (type commit).
TABLES = {
    "R0": [
        node("a.txt", "blob", "100644", "A"),
        node("run.sh", "blob", "100755", "S"),
        node("sub", "tree", "040000", "T1"),
        node(".mirror-binary", "tree", "040000", "T3"),
    ],
    "T1": [
        node("b.txt", "blob", "100644", "B"),
        node("deep", "tree", "040000", "T2"),
        node("vendor", "commit", "160000", "G"),
    ],
    "T2": [
        node("c.md", "blob", "100644", "C"),
        node("exec.sh", "blob", "100755", "E"),
        node("link.sh", "blob", "120000", "L"),
    ],
    "T3": [
        node("README.md", "blob", "100644", "R"),
        node("docs", "tree", "040000", "T4"),
    ],
    "T4": [
        node("resources", "tree", "040000", "T5"),
    ],
    "T5": [
        node("x.png.b64", "blob", "100644", "X"),
    ],
}

# Tree SHAs reachable as directories, used to count expected walk calls.
DIRECTORY_SHAS = {"R0", "T1", "T2", "T3", "T4", "T5"}


def flatten(tables: dict) -> list:
    """Expand the per-directory tables into a recursive flat listing."""
    flat: list[dict] = []
    stack: list[tuple[str, str]] = [("R0", "")]
    while stack:
        tree_sha, prefix = stack.pop()
        for item in tables[tree_sha]:
            flat.append(node(f"{prefix}{item['path']}", item["type"],
                             item["mode"], item["sha"]))
            if item["type"] == "tree":
                stack.append((item["sha"], f"{prefix}{item['path']}/"))
    flat.sort(key=lambda item: item["path"])
    return flat


def expected_entries() -> dict:
    return {
        item["path"]: {"mode": item["mode"], "type": item["type"], "sha": item["sha"]}
        for item in flatten(TABLES)
    }


class FakeGitHub(mp.GitHub):
    """GitHub client with canned trees; never performs a request."""

    def __init__(self, recursive_payload: list, truncated: bool):
        super().__init__(token=None)
        self._payload = recursive_payload
        self._truncated = truncated
        self.calls: list[tuple[str, bool]] = []

    def default_branch(self, repo: str) -> str:
        return "main"

    def commit_tree(self, repo: str, ref: str) -> tuple[str, str]:
        return ("c" * 40, "R0")

    def tree(self, repo: str, tree_sha: str, recursive: bool) -> dict:
        self.calls.append((tree_sha, recursive))
        if recursive:
            return {"sha": tree_sha, "tree": self._payload, "truncated": self._truncated}
        return {"sha": tree_sha, "tree": TABLES[tree_sha], "truncated": False}


class TruncatedTreeFallbackTest(unittest.TestCase):
    def test_truncated_response_triggers_directory_walk(self):
        # The API claims truncation and hands back only a fragment. If the
        # fragment were trusted, entries would be {"a.txt"}.
        fragment = [node("a.txt", "blob", "100644", "A")]
        gh = FakeGitHub(recursive_payload=fragment, truncated=True)

        info, entries = mp.list_entries(gh, "owner/repo", None)

        self.assertTrue(info["truncated"], "fixture must report truncation")
        self.assertEqual(info["ref"], "main", "default branch should be resolved")
        self.assertEqual(info["commit"], "c" * 40)
        self.assertEqual(info["tree"], "R0")

        # First call is the recursive one, then one non-recursive call per directory.
        self.assertEqual(gh.calls[0], ("R0", True), "recursive probe must come first")
        walk_calls = gh.calls[1:]
        self.assertTrue(all(not recursive for _, recursive in walk_calls),
                        f"walk must be non-recursive, got {walk_calls}")
        self.assertEqual({sha for sha, _ in walk_calls}, DIRECTORY_SHAS,
                         "every reachable directory must be walked exactly once")
        self.assertEqual(len(walk_calls), len(DIRECTORY_SHAS))

        self.assertEqual(entries, expected_entries(), "walk must return the full entry set")

    def test_walk_preserves_every_mode(self):
        gh = FakeGitHub(recursive_payload=[], truncated=True)
        _, entries = mp.list_entries(gh, "owner/repo", "main")

        modes = {path: value["mode"] for path, value in entries.items()}
        self.assertEqual(modes["run.sh"], "100755")
        self.assertEqual(modes["sub/deep/exec.sh"], "100755")
        self.assertEqual(modes["sub/deep/link.sh"], "120000")
        self.assertEqual(modes["sub/vendor"], "160000")
        self.assertEqual(modes["a.txt"], "100644")
        self.assertEqual(modes[".mirror-binary/docs/resources/x.png.b64"], "100644")
        self.assertEqual(modes["sub"], "040000")

        histogram: dict[str, int] = {}
        for mode in modes.values():
            histogram[mode] = histogram.get(mode, 0) + 1
        self.assertEqual(histogram, {"100644": 5, "100755": 2, "120000": 1,
                                     "160000": 1, "040000": 5})

    def test_untruncated_path_needs_no_walk(self):
        gh = FakeGitHub(recursive_payload=flatten(TABLES), truncated=False)
        info, entries = mp.list_entries(gh, "owner/repo", "main")

        self.assertFalse(info["truncated"])
        self.assertEqual(gh.calls, [("R0", True)], "no walk when the response is complete")
        self.assertEqual(entries, expected_entries())

    def test_walk_and_recursive_paths_agree(self):
        walk_gh = FakeGitHub(recursive_payload=[node("a.txt", "blob", "100644", "A")],
                             truncated=True)
        recursive_gh = FakeGitHub(recursive_payload=flatten(TABLES), truncated=False)

        _, walked = mp.list_entries(walk_gh, "owner/repo", "main")
        _, recursive = mp.list_entries(recursive_gh, "owner/repo", "main")

        self.assertEqual(walked, recursive)
        self.assertEqual(len(walked), len(flatten(TABLES)))
        self.assertEqual(len(walked), 14)


class CompareTypeTest(unittest.TestCase):
    def setUp(self):
        self.empty = {"relocations": [], "mirror_only": []}

    def test_directory_replaced_by_file_is_reported(self):
        upstream = {"docs": {"mode": "040000", "type": "tree", "sha": "T"}}
        mirror = {"docs": {"mode": "100644", "type": "blob", "sha": "B"}}
        kinds = [f["kind"] for f in mp.compare(upstream, mirror, self.empty, [])]
        self.assertEqual(kinds, ["type"],
                         "upstream tree vs mirror blob must not be silently ignored")

    def test_file_replaced_by_directory_is_reported(self):
        upstream = {"docs": {"mode": "100644", "type": "blob", "sha": "B"}}
        mirror = {"docs": {"mode": "040000", "type": "tree", "sha": "T"}}
        kinds = [f["kind"] for f in mp.compare(upstream, mirror, self.empty, [])]
        self.assertEqual(kinds, ["type"])

    def test_identical_trees_report_nothing(self):
        node = {"mode": "040000", "type": "tree", "sha": "T"}
        self.assertEqual(mp.compare({"docs": node}, {"docs": node}, self.empty, []), [])

    def test_blob_not_returned_inline_is_an_error(self):
        gh = mp.GitHub(None)
        with mock.patch.object(gh, "_request",
                               return_value={"encoding": "none", "content": ""}):
            with self.assertRaises(mp.ParityError) as ctx:
                gh.blob_bytes("owner/repo", "abc123")
        self.assertIn("not returned inline", str(ctx.exception))


class BackendSurfaceTest(unittest.TestCase):
    """main() reads both backends through source.entries()."""

    def test_github_entries_delegates_to_list_entries(self):
        gh = mp.GitHub(None)
        with mock.patch.object(mp, "list_entries",
                               return_value=("info", "entries")) as fake:
            self.assertEqual(gh.entries("owner/repo", "main"), ("info", "entries"))
        fake.assert_called_once_with(gh, "owner/repo", "main")


def _response(payload: dict, headers=None):
    class _Resp:
        def __init__(self):
            # A real HTTPResponse always carries headers; the client reads
            # x-ratelimit-* from them, so the double must provide them too.
            self.headers = headers or email.message.Message()

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps(payload).encode()

    return _Resp()


def _http_error(url: str, code: int, body: bytes = b"", headers=None):
    return urllib.error.HTTPError(url, code, f"status {code}",
                                  headers or email.message.Message(),
                                  io.BytesIO(body))


class HttpRetryTest(unittest.TestCase):
    def _run(self, failures, *, max_attempts=4, headers=None, body=b"", max_delay=1.0):
        """Call _request with the first len(failures) statuses failing."""
        state = {"calls": 0}
        slept: list[float] = []

        def fake_urlopen(req, timeout=60):
            state["calls"] += 1
            if state["calls"] <= len(failures):
                raise _http_error(req.full_url, failures[state["calls"] - 1],
                                  body, headers)
            return _response({"ok": True})

        gh = mp.GitHub(None, max_attempts=max_attempts, base_delay=0.01,
                       max_delay=max_delay)
        with mock.patch.object(mp.urllib.request, "urlopen", fake_urlopen), \
                mock.patch.object(mp.time, "sleep", slept.append):
            return gh._request("/x"), state["calls"], slept

    def test_retries_429_then_succeeds(self):
        result, calls, slept = self._run([429, 429], body=b"rate limit")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls, 3, "two throttled attempts then the real one")
        self.assertEqual(len(slept), 2)
        self.assertTrue(all(delay > 0 for delay in slept))

    def test_retries_5xx(self):
        for status in (500, 502, 503, 504):
            with self.subTest(status=status):
                result, calls, _ = self._run([status])
                self.assertEqual(result, {"ok": True})
                self.assertEqual(calls, 2)

    def test_retry_after_header_is_honoured(self):
        headers = email.message.Message()
        headers["Retry-After"] = "0.5"
        result, calls, slept = self._run([503], headers=headers)
        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls, 2)
        self.assertEqual(slept, [0.5], "wait exactly what the server asked for")

    def test_retry_after_beyond_patience_fails_fast(self):
        headers = email.message.Message()
        headers["Retry-After"] = "120"
        slept: list[float] = []

        def fake_urlopen(req, timeout=60):
            raise _http_error(req.full_url, 503, b"unavailable", headers)

        gh = mp.GitHub(None, max_attempts=4, base_delay=0.01, max_delay=1.0)
        with mock.patch.object(mp.urllib.request, "urlopen", fake_urlopen), \
                mock.patch.object(mp.time, "sleep", slept.append):
            with self.assertRaises(mp.ParityError):
                gh._request("/x")
        self.assertEqual(slept, [], "a 120s pause cannot be waited out under a 1s cap")

    def test_quota_reset_beyond_patience_fails_fast(self):
        import time as _time
        headers = email.message.Message()
        headers["X-RateLimit-Remaining"] = "0"
        headers["X-RateLimit-Reset"] = str(int(_time.time()) + 1800)
        slept: list[float] = []
        calls = {"n": 0}

        def fake_urlopen(req, timeout=60):
            calls["n"] += 1
            raise _http_error(req.full_url, 403, b"API rate limit exceeded", headers)

        gh = mp.GitHub(None, max_attempts=4, base_delay=0.01, max_delay=8.0)
        with mock.patch.object(mp.urllib.request, "urlopen", fake_urlopen), \
                mock.patch.object(mp.time, "sleep", slept.append):
            with self.assertRaises(mp.ParityError) as ctx:
                gh._request("/x")
        self.assertEqual(calls["n"], 1, "one attempt, no futile retries")
        self.assertEqual(slept, [])
        self.assertIn("rate limit", str(ctx.exception))

    def test_rate_limited_403_is_retried(self):
        result, calls, _ = self._run([403], body=b"API rate limit exceeded")
        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls, 2)

    def test_404_is_not_retried(self):
        slept: list[float] = []

        def fake_urlopen(req, timeout=60):
            raise _http_error(req.full_url, 404, b'{"message":"Not Found"}')

        gh = mp.GitHub(None, base_delay=0.01)
        with mock.patch.object(mp.urllib.request, "urlopen", fake_urlopen), \
                mock.patch.object(mp.time, "sleep", slept.append):
            with self.assertRaises(mp.ParityError) as ctx:
                gh._request("/x")
        message = str(ctx.exception)
        self.assertIn("404", message)
        self.assertIn("GITHUB_TOKEN", message,
                      "without a token the 404 must explain that private repos need one")
        self.assertEqual(slept, [], "a missing repo/ref must fail immediately")

    def test_401_names_bad_credentials(self):
        def fake_urlopen(req, timeout=60):
            raise _http_error(req.full_url, 401, b'{"message":"Bad credentials"}')

        gh = mp.GitHub("bad-token", base_delay=0.01)
        with mock.patch.object(mp.urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(mp.ParityError) as ctx:
                gh._request("/x")
        self.assertIn("bad credentials", str(ctx.exception))

    def test_404_with_token_suggests_access_problem(self):
        def fake_urlopen(req, timeout=60):
            raise _http_error(req.full_url, 404, b'{"message":"Not Found"}')

        gh = mp.GitHub("dummy-token", base_delay=0.01)
        with mock.patch.object(mp.urllib.request, "urlopen", fake_urlopen):
            with self.assertRaises(mp.ParityError) as ctx:
                gh._request("/x")
        message = str(ctx.exception)
        self.assertIn("check it can read this repository", message)
        self.assertNotIn("private repositories need GITHUB_TOKEN", message,
                         "do not blame the token's absence when one is set")

    def test_gives_up_after_max_attempts(self):
        gh = mp.GitHub(None, max_attempts=3, base_delay=0.01, max_delay=0.01)
        calls = {"n": 0}

        def fake_urlopen(req, timeout=60):
            calls["n"] += 1
            raise _http_error(req.full_url, 503, b"unavailable")

        with mock.patch.object(mp.urllib.request, "urlopen", fake_urlopen), \
                mock.patch.object(mp.time, "sleep", lambda _d: None):
            with self.assertRaises(mp.ParityError) as ctx:
                gh._request("/x")
        self.assertEqual(calls["n"], 3)
        self.assertIn("503", str(ctx.exception))


class RefSetTest(unittest.TestCase):
    """Branch and tag names are compared; commits are not."""

    UP = {"refs/heads/main": "a" * 40, "refs/tags/v1": "b" * 40}
    MIR = {"refs/heads/main": "c" * 40, "refs/tags/v1": "d" * 40}

    def test_rewritten_commits_under_the_same_names_are_parity(self):
        self.assertEqual(mp.compare_refs(self.UP, self.MIR, []), [])

    def test_mirror_only_ref_is_always_a_finding(self):
        mirror = dict(self.MIR, **{"refs/heads/stray": "e" * 40})
        findings = mp.compare_refs(self.UP, mirror, [])
        self.assertEqual([f["kind"] for f in findings], ["ref-extra"])
        self.assertEqual(findings[0]["path"], "refs/heads/stray")

    def test_upstream_only_ref_is_a_finding_only_in_strict_mode(self):
        upstream = dict(self.UP, **{"refs/tags/v2": "e" * 40})
        self.assertEqual(mp.compare_refs(upstream, self.MIR, []), [])
        findings = mp.compare_refs(upstream, self.MIR, [], strict=True)
        self.assertEqual([f["kind"] for f in findings], ["ref-missing"])
        self.assertEqual(findings[0]["path"], "refs/tags/v2")

    def test_allow_globs_accept_a_known_difference(self):
        mirror = dict(self.MIR, **{"refs/heads/releases/x": "e" * 40})
        findings = mp.compare_refs(self.UP, mirror, ["refs/heads/releases/*"])
        self.assertEqual(findings, [])

    def test_allow_globs_apply_to_strict_mode_too(self):
        upstream = dict(self.UP, **{"refs/tags/v2": "e" * 40})
        findings = mp.compare_refs(upstream, self.MIR, ["refs/tags/*"], strict=True)
        self.assertEqual(findings, [])

    def test_the_pinned_ref_may_be_renamed_on_the_mirror(self):
        upstream = {"refs/heads/master": "a" * 40}
        mirror = {"refs/heads/main": "c" * 40}
        findings = mp.compare_refs(upstream, mirror, [], strict=True,
                                   skip=mp.pinned_ref_names("master", "main"))
        self.assertEqual(findings, [],
                         "the matrix declares the master -> main pairing")

    def test_a_stray_branch_beside_a_renamed_pinned_ref_is_still_reported(self):
        upstream = {"refs/heads/master": "a" * 40}
        mirror = {"refs/heads/main": "c" * 40, "refs/heads/stray": "e" * 40}
        findings = mp.compare_refs(upstream, mirror, [],
                                   skip=mp.pinned_ref_names("master", "main"))
        self.assertEqual([f["path"] for f in findings], ["refs/heads/stray"])

    def test_vanished_tag_on_the_mirror_is_reported(self):
        # upstream dropped v1; the mirror still advertises it
        findings = mp.compare_refs({"refs/heads/main": "a" * 40}, self.MIR, [])
        self.assertEqual([f["path"] for f in findings], ["refs/tags/v1"])


GIT_ENV = {
    "GIT_AUTHOR_NAME": "fixture", "GIT_AUTHOR_EMAIL": "fixture@example.com",
    "GIT_COMMITTER_NAME": "fixture", "GIT_COMMITTER_EMAIL": "fixture@example.com",
    "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+0000",
    "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+0000",
    "GIT_TERMINAL_PROMPT": "0", "GIT_CONFIG_NOSYSTEM": "1",
}


def _git(cwd: str, *args: str) -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True,
                          env={**os.environ, **GIT_ENV})
    if proc.returncode != 0:
        raise AssertionError(f"git {' '.join(args)} failed: "
                             f"{proc.stderr.decode()[:400]}")
    return proc.stdout.decode()


class Repo:
    """A throwaway repository, published for cloning under remotes/<owner>/<name>."""

    def __init__(self, root: str, owner: str, name: str):
        self.root = root
        self.repo = f"{owner}/{name}"
        self.remotes = os.path.join(root, "remotes")
        self.bare = os.path.join(self.remotes, owner, name)
        self.work = tempfile.mkdtemp(dir=root)
        _git(self.work, "-c", "init.defaultBranch=main", "init", "-q")

    @property
    def url_base(self) -> str:
        return "file://" + self.remotes

    def write(self, path: str, data: bytes = b"", *, mode: int | None = None,
              symlink: str | None = None) -> None:
        full = os.path.join(self.work, path)
        parent = os.path.dirname(full)
        if parent:
            os.makedirs(parent, exist_ok=True)
        if symlink is not None:
            os.symlink(symlink, full)
            return
        with open(full, "wb") as handle:
            handle.write(data)
        if mode is not None:
            os.chmod(full, mode)

    def commit(self, message: str = "fixture") -> str:
        _git(self.work, "add", "-A")
        _git(self.work, "commit", "-q", "-m", message)
        return _git(self.work, "rev-parse", "HEAD").strip()

    def publish(self) -> None:
        shutil.rmtree(self.bare, ignore_errors=True)
        os.makedirs(os.path.dirname(self.bare), exist_ok=True)
        _git(self.root, "clone", "--bare", "--quiet", self.work, self.bare)

    def rev(self, spec: str) -> str:
        return _git(self.bare, "rev-parse", spec).strip()


@unittest.skipUnless(shutil.which("git"), "the clone backend needs git")
class GitCloneBackendTest(unittest.TestCase):
    """The quota-free path: anonymous clones listed with git ls-tree."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = self.tmp.name

    def reader(self, repo: Repo) -> mp.GitClone:
        clone = mp.GitClone(repo.url_base)
        self.addCleanup(clone.close)
        return clone

    def test_entries_match_git_itself(self):
        up = Repo(self.root, "daynis-olman", "thing")
        up.write("a.txt", b"alpha\n")
        up.write("run.sh", b"#!/bin/sh\n", mode=0o755)
        up.write("sub/b.txt", b"beta\n")
        up.write("sub/deep/c.md", b"gamma\n")
        up.write("link", symlink="a.txt")
        up.commit()
        up.publish()

        info, entries = self.reader(up).entries(up.repo, "main")

        self.assertEqual(info["ref"], "main")
        self.assertEqual(info["commit"], up.rev("main"))
        self.assertEqual(info["tree"], up.rev("main^{tree}"))
        self.assertEqual(info["entries"], len(entries))
        self.assertFalse(info["truncated"], "a clone is never truncated")
        self.assertEqual(entries["a.txt"]["sha"], up.rev("main:a.txt"))
        self.assertEqual(entries["sub/deep/c.md"]["sha"], up.rev("main:sub/deep/c.md"))
        self.assertEqual(entries["run.sh"]["mode"], "100755")
        self.assertEqual(entries["link"]["mode"], "120000")
        self.assertEqual(entries["sub"]["mode"], "040000")
        self.assertEqual(entries["sub"]["type"], "tree")

    def test_default_branch_is_resolved_from_the_clone(self):
        up = Repo(self.root, "daynis-olman", "thing")
        up.write("a.txt", b"alpha\n")
        up.commit()
        up.publish()

        info, _ = self.reader(up).entries(up.repo, None)
        self.assertEqual(info["ref"], "main")

    def test_blob_bytes_come_from_the_clone(self):
        up = Repo(self.root, "daynis-olman", "thing")
        up.write("a.txt", b"alpha\n")
        up.commit()
        up.publish()
        clone = self.reader(up)
        _, entries = clone.entries(up.repo, "main")

        data = clone.blob_bytes(up.repo, entries["a.txt"]["sha"])

        self.assertEqual(data, b"alpha\n")
        self.assertEqual(mp.git_blob_sha(data), entries["a.txt"]["sha"])

    def test_refs_are_listed_without_cloning(self):
        up = Repo(self.root, "daynis-olman", "thing")
        up.write("a.txt", b"alpha\n")
        up.commit()
        _git(up.work, "branch", "side")
        _git(up.work, "tag", "v1")
        up.publish()

        refs = self.reader(up).refs(up.repo)

        self.assertEqual(sorted(refs), ["refs/heads/main", "refs/heads/side",
                                        "refs/tags/v1"])
        self.assertEqual(refs["refs/heads/main"], up.rev("main"))

    def test_annotated_tag_peel_is_not_a_ref_of_its_own(self):
        up = Repo(self.root, "daynis-olman", "thing")
        up.write("a.txt", b"alpha\n")
        up.commit()
        _git(up.work, "tag", "-a", "v1", "-m", "annotated")
        up.publish()

        refs = self.reader(up).refs(up.repo)

        self.assertEqual(sorted(refs), ["refs/heads/main", "refs/tags/v1"],
                         "the peeled '^{}' entry is the tag target, not a ref")

    def test_missing_repository_points_at_the_api_route(self):
        ghost = Repo(self.root, "daynis-olman", "ghost")  # never published
        with self.assertRaises(mp.ParityError) as ctx:
            self.reader(ghost).entries(ghost.repo, "main")

        message = str(ctx.exception)
        self.assertIn("cannot clone", message)
        self.assertIn("--backend api", message,
                      "a private or renamed repository needs the token route")

    def _relocated_pair(self):
        payload = b"\x89PNG\r\n\x1a\n" + bytes(range(64))
        up = Repo(self.root, "daynis-olman", "thing")
        up.write("app.png", payload)
        up.write("a.txt", b"alpha\n")
        up.commit()
        up.publish()

        mir = Repo(self.root, "j-dhl", "thing")
        mir.write("a.txt", b"alpha\n")
        mir.write(".mirror-binary/app.png.b64", base64.b64encode(payload) + b"\n")
        mir.write(".mirror-binary/README.md", b"payloads live here\n")
        mir.commit()
        mir.publish()

        relocations = {
            "relocations": [{"upstream": "app.png",
                             "mirror": [".mirror-binary/app.png.b64"],
                             "encoding": "base64"}],
            "mirror_only": [".mirror-binary/README.md"],
        }
        return up, mir, relocations, payload

    def test_relocated_file_reaches_parity_through_clones(self):
        up, mir, relocations, _ = self._relocated_pair()
        clone = self.reader(up)
        _, up_entries = clone.entries(up.repo, "main")
        _, mir_entries = clone.entries(mir.repo, "main")

        findings = mp.compare(up_entries, mir_entries, relocations, [],
                              source=clone, mirror_repo=mir.repo)

        self.assertEqual(findings, [], "decoding through the clone must find parity")

    def test_corrupted_payload_is_reported_through_clones(self):
        up, mir, relocations, payload = self._relocated_pair()
        mir.write(".mirror-binary/app.png.b64", base64.b64encode(payload + b"x") + b"\n")
        mir.commit("corrupt the payload")
        mir.publish()

        clone = self.reader(up)
        _, up_entries = clone.entries(up.repo, "main")
        _, mir_entries = clone.entries(mir.repo, "main")
        findings = mp.compare(up_entries, mir_entries, relocations, [],
                              source=clone, mirror_repo=mir.repo)

        self.assertEqual([f["kind"] for f in findings], ["relocation-content"])

    def test_main_with_git_backend_never_calls_the_api(self):
        up, mir, relocations, _ = self._relocated_pair()
        reloc_path = os.path.join(self.root, "relocs.json")
        with open(reloc_path, "w", encoding="utf-8") as handle:
            json.dump(relocations, handle)
        ledger = os.path.join(self.root, "ledger.json")
        seen = os.path.join(self.root, "seen.json")

        def forbidden(*args, **kwargs):
            raise AssertionError("the git backend must not touch the REST API")

        out = io.StringIO()
        with mock.patch.object(mp.urllib.request, "urlopen", forbidden), \
                contextlib.redirect_stdout(out):
            code = mp.main(["--backend", "git",
                            "--upstream", f"{up.repo}@main",
                            "--mirror", f"{mir.repo}@main",
                            "--relocations", reloc_path,
                            "--git-url-base", up.url_base,
                            "--ledger", ledger, "--seen", seen])

        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("backend   git", out.getvalue())
        self.assertIn("no API requests", out.getvalue())
        with open(ledger, "r", encoding="utf-8") as handle:
            record = json.load(handle)["legs"]["thing"]
        self.assertEqual(record["result"], "parity")
        self.assertEqual(record["upstream"]["commit"], up.rev("main"))
        self.assertRegex(record["state_changed_at"],
                         r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

        # The tracked ledger records the state change; the side file records
        # that this run confirmed it, and gets a precise timestamp either way.
        with open(seen, "r", encoding="utf-8") as handle:
            seen_record = json.load(handle)["legs"]["thing"]
        self.assertRegex(seen_record["last_seen"],
                         r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        self.assertEqual(seen_record["mirror"], mir.rev("main"))

    def test_stray_mirror_branch_fails_the_leg(self):
        up, mir, relocations, _ = self._relocated_pair()
        _git(mir.work, "branch", "stray")
        mir.publish()
        reloc_path = os.path.join(self.root, "relocs.json")
        with open(reloc_path, "w", encoding="utf-8") as handle:
            json.dump(relocations, handle)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = mp.main(["--backend", "git",
                            "--upstream", f"{up.repo}@main",
                            "--mirror", f"{mir.repo}@main",
                            "--relocations", reloc_path,
                            "--git-url-base", up.url_base])

        self.assertEqual(code, 1, "a ref only the mirror has is a difference")
        self.assertRegex(out.getvalue(), r"REF-EXTRA\s+refs/heads/stray")

    def test_refs_can_be_switched_off(self):
        up, mir, relocations, _ = self._relocated_pair()
        _git(mir.work, "branch", "stray")
        mir.publish()
        reloc_path = os.path.join(self.root, "relocs.json")
        with open(reloc_path, "w", encoding="utf-8") as handle:
            json.dump(relocations, handle)

        with contextlib.redirect_stdout(io.StringIO()):
            code = mp.main(["--backend", "git", "--refs", "none",
                            "--upstream", f"{up.repo}@main",
                            "--mirror", f"{mir.repo}@main",
                            "--relocations", reloc_path,
                            "--git-url-base", up.url_base])

        self.assertEqual(code, 0, "--refs none restores tree-only comparison")

    def test_strict_mode_reports_an_upstream_ref_the_mirror_lacks(self):
        up, mir, relocations, _ = self._relocated_pair()
        _git(up.work, "tag", "v9.9.9")
        up.publish()
        reloc_path = os.path.join(self.root, "relocs.json")
        with open(reloc_path, "w", encoding="utf-8") as handle:
            json.dump(relocations, handle)

        with contextlib.redirect_stdout(io.StringIO()):
            default = mp.main(["--backend", "git",
                               "--upstream", f"{up.repo}@main",
                               "--mirror", f"{mir.repo}@main",
                               "--relocations", reloc_path,
                               "--git-url-base", up.url_base])
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            strict = mp.main(["--backend", "git", "--refs", "strict",
                              "--upstream", f"{up.repo}@main",
                              "--mirror", f"{mir.repo}@main",
                              "--relocations", reloc_path,
                              "--git-url-base", up.url_base])

        self.assertEqual(default, 0, "one pinned ref is mirrored, tags are not")
        self.assertEqual(strict, 1)
        self.assertRegex(out.getvalue(), r"REF-GONE\s+refs/tags/v9\.9\.9")

    def test_explicit_git_backend_reports_a_clone_failure(self):
        ghost = Repo(self.root, "daynis-olman", "ghost")
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = mp.main(["--backend", "git",
                            "--upstream", f"{ghost.repo}@main",
                            "--mirror", f"{ghost.repo}@main",
                            "--git-url-base", ghost.url_base])

        self.assertEqual(code, 2, "an unreadable repository is an error, not drift")
        self.assertIn("cannot clone", err.getvalue())

    def test_auto_falls_back_to_the_api(self):
        entries = {"a.txt": {"mode": "100644", "type": "blob", "sha": "a" * 40}}
        info = {"repo": "daynis-olman/thing", "ref": "main", "commit": "c" * 40,
                "tree": "d" * 40, "entries": 1, "truncated": False}

        class BrokenClone:
            def __init__(self, *args, **kwargs):
                pass

            def entries(self, repo, ref):
                raise mp.ParityError("no git here")

            def close(self):
                pass

        class FakeApi:
            quota = {"limit": None, "remaining": None, "reset": None}
            stats = {"charged": 0}

            def __init__(self, *args, **kwargs):
                pass

            def entries(self, repo, ref):
                return info, entries

            def flush_cache(self):
                pass

        err = io.StringIO()
        with mock.patch.object(mp, "GitClone", BrokenClone), \
                mock.patch.object(mp, "GitHub", FakeApi), \
                contextlib.redirect_stderr(err), \
                contextlib.redirect_stdout(io.StringIO()):
            code = mp.main(["--upstream", "daynis-olman/thing@main",
                            "--mirror", "j-dhl/thing@main"])

        self.assertEqual(code, 0)
        self.assertIn("falling back to the API", err.getvalue())


if __name__ == "__main__":
    unittest.main(verbosity=2)
