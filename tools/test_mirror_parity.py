#!/usr/bin/env python3
"""Offline checks for the truncated-tree fallback in mirror_parity.

No network and no token: the GitHub client is stubbed so that
``tree(..., recursive=True)`` reports ``truncated: true`` together with a
partial payload. That forces ``list_entries`` to discard the response and
walk every directory with ``recursive=False``. The tests assert the walk
returns the complete entry set with the correct modes, and that it agrees
with the non-truncated recursive path.

Run with:
    python3 tools/test_mirror_parity.py
    python3 -m unittest discover -s tools -p 'test_*.py'
"""

from __future__ import annotations

import os
import sys
import unittest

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


if __name__ == "__main__":
    unittest.main(verbosity=2)
