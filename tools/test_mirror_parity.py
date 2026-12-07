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

import email.message
import io
import json
import os
import sys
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


def _response(payload: dict):
    class _Resp:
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
