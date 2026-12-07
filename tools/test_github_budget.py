#!/usr/bin/env python3
"""Offline checks for the API client's rate-limit and ETag behaviour.

GitHub does not charge for a 304 only when the request carried an
Authorization header, so the client has to know the difference rather than
assume every revalidation is free. These tests run a fake server that behaves
the way GitHub documents: ETag plus If-None-Match yields 304, repeat reads of
the same URL inside one process are served from memory, and x-ratelimit-*
headers move as the budget is spent.

No network and no token: urlopen is patched.

Run with:
    python3 tools/test_github_budget.py
"""

from __future__ import annotations

import email.message
import io
import json
import os
import sys
import tempfile
import time
import unittest
import urllib.error
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mirror_parity as mp  # noqa: E402


class Response:
    """What urlopen returns: a body and headers."""

    def __init__(self, payload: dict, headers: dict[str, str]):
        self._body = json.dumps(payload).encode("utf-8")
        message = email.message.Message()
        for name, value in headers.items():
            message[name] = value
        self.headers = message

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Server:
    """A fake GitHub that honours If-None-Match and spends a budget."""

    def __init__(self, remaining: int = 60, limit: int = 60, charge_304: bool = True):
        self.bodies: dict[str, dict] = {}
        self.etags: dict[str, str] = {}
        self.remaining = remaining
        self.limit = limit
        self.charge_304 = charge_304
        self.requests: list[dict] = []

    def put(self, url: str, payload: dict) -> None:
        self.bodies[url] = payload
        self.etags[url] = '"%d"' % len(self.etags)

    def _headers(self) -> dict[str, str]:
        return {"X-RateLimit-Limit": str(self.limit),
                "X-RateLimit-Remaining": str(self.remaining),
                "X-RateLimit-Reset": str(int(time.time()) + 900)}

    def urlopen(self, req, timeout=60):
        seen = {"url": req.full_url,
                "if_none_match": req.get_header("If-none-match"),
                "authorization": req.get_header("Authorization")}
        self.requests.append(seen)
        url = req.full_url
        if url not in self.bodies:
            raise urllib.error.HTTPError(url, 404, "status 404",
                                         _message(), io.BytesIO(b'{"message":"Not Found"}'))
        if seen["if_none_match"] == self.etags[url]:
            if self.charge_304:
                self.remaining -= 1
            raise urllib.error.HTTPError(url, 304, "status 304",
                                         _headers(self._headers()), io.BytesIO(b""))
        self.remaining -= 1
        headers = self._headers()
        headers["ETag"] = self.etags[url]
        return Response(self.bodies[url], headers)


def _message() -> email.message.Message:
    return email.message.Message()


def _headers(values: dict[str, str]) -> email.message.Message:
    message = email.message.Message()
    for name, value in values.items():
        message[name] = value
    return message


class BudgetTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = os.path.join(self.tmp.name, "cache.json")

    def _client(self, server: Server, token: str | None = None,
                cache: str | None = None) -> mp.GitHub:
        patcher = mock.patch.object(mp.urllib.request, "urlopen", server.urlopen)
        patcher.start()
        self.addCleanup(patcher.stop)
        return mp.GitHub(token, cache_path=cache or self.cache)

    def test_requests_spend_the_reported_budget(self):
        server = Server(remaining=5)
        server.put("https://api.github.com/x", {"ok": 1})
        gh = self._client(server)
        gh._request("/x")
        self.assertEqual(gh.quota["remaining"], 4)
        self.assertEqual(gh.quota["limit"], 60)
        self.assertEqual(gh.stats["charged"], 0,
                         "the first response has no earlier value to compare with")
        gh._request("/x")
        self.assertEqual(gh.quota["remaining"], 4, "memoised, so nothing was spent")
        self.assertEqual(gh.stats["memo"], 1)

    def test_repeat_read_inside_one_process_does_not_reach_the_network(self):
        server = Server()
        server.put("https://api.github.com/x", {"ok": 1})
        gh = self._client(server)
        gh._request("/x")
        gh._request("/x")
        self.assertEqual(len(server.requests), 1)

    def test_cache_revalidates_with_if_none_match_and_reuses_the_body(self):
        # charge_304=False is what GitHub does for an authenticated request.
        server = Server(charge_304=False)
        server.put("https://api.github.com/x", {"ok": 1})
        first = self._client(server, token="tkn")
        self.assertEqual(first._request("/x"), {"ok": 1})
        first.flush_cache()

        second = self._client(server, token="tkn")
        self.assertEqual(second._request("/x"), {"ok": 1})
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(server.requests[1]["if_none_match"], server.etags[
            "https://api.github.com/x"])
        self.assertEqual(second.stats["not_modified"], 1)
        self.assertEqual(second.stats["charged"], 0,
                         "an authenticated 304 is not charged, so nothing shrank")

    def test_anonymous_304_is_reported_as_charged(self):
        server = Server(remaining=30, charge_304=True)
        server.put("https://api.github.com/x", {"ok": 1})
        first = self._client(server)
        first._request("/x")
        first.flush_cache()

        second = self._client(server)
        self.assertEqual(second._request("/x"), {"ok": 1})
        self.assertEqual(second.stats["not_modified"], 1)
        self.assertEqual(second.stats["charged"], 1,
                         "the drop from 30 to 29 is a spent request")
        self.assertEqual(second.stats["charged_not_modified"], 1,
                         "and the line says the 304 was to blame")

    def test_changed_response_refreshes_the_cached_body(self):
        server = Server()
        server.put("https://api.github.com/x", {"ok": 1})
        first = self._client(server, token="tkn")
        first._request("/x")
        first.flush_cache()

        server.put("https://api.github.com/x", {"ok": 2})
        second = self._client(server, token="tkn")
        self.assertEqual(second._request("/x"), {"ok": 2})
        self.assertEqual(second.stats["not_modified"], 0)

        third = self._client(server, token="tkn")
        self.assertEqual(third._request("/x"), {"ok": 2},
                         "the refreshed body was cached, not the stale one")

    def test_a_304_without_a_cached_body_is_an_error(self):
        server = Server()
        server.put("https://api.github.com/x", {"ok": 1})

        def urlopen(req, timeout=60):
            raise urllib.error.HTTPError(req.full_url, 304, "status 304",
                                         _headers({"X-RateLimit-Remaining": "10"}),
                                         io.BytesIO(b""))

        gh = mp.GitHub(None, cache_path=self.cache)
        with mock.patch.object(mp.urllib.request, "urlopen", urlopen):
            with self.assertRaises(mp.ParityError) as ctx:
                gh._request("/x")
        self.assertIn("304", str(ctx.exception))

    def test_anonymous_body_is_not_revalidated_under_a_token(self):
        server = Server()
        server.put("https://api.github.com/x", {"ok": 1})
        anon = self._client(server)
        anon._request("/x")
        anon.flush_cache()

        authed = self._client(server, token="tkn")
        authed._request("/x")
        self.assertIsNone(server.requests[-1]["if_none_match"],
                          "an ETag from an anonymous read is a different context")
        self.assertEqual(server.requests[-1]["authorization"], "Bearer tkn")

    def test_corrupt_cache_is_ignored(self):
        server = Server()
        server.put("https://api.github.com/x", {"ok": 1})
        with open(self.cache, "w", encoding="utf-8") as handle:
            handle.write("{not json")
        gh = self._client(server)
        self.assertEqual(gh._request("/x"), {"ok": 1})

    def test_cache_is_not_written_when_nothing_was_learned(self):
        server = Server()
        server.put("https://api.github.com/x", {"ok": 1})
        gh = self._client(server)
        gh.flush_cache()
        self.assertFalse(os.path.exists(self.cache),
                         "an empty pass must not leave a file behind")


class AnonymousAdviceTest(unittest.TestCase):
    def test_charged_304s_without_a_token_are_explained(self):
        note = mp.anonymous_304_note(
            {"stats": {"charged_not_modified": 28}}, None)
        self.assertIn("28 revalidated response(s) were charged", note)
        self.assertIn("GITHUB_TOKEN", note)

    def test_a_token_needs_no_advice(self):
        self.assertIsNone(mp.anonymous_304_note(
            {"stats": {"charged_not_modified": 28}}, "tkn"),
            "with a token those 304s cost nothing, so there is nothing to say")

    def test_nothing_spent_says_nothing(self):
        self.assertIsNone(mp.anonymous_304_note({"stats": {"charged_not_modified": 0}}, None))
        self.assertIsNone(mp.anonymous_304_note(None, None))


class QuotaLineTest(unittest.TestCase):
    def test_nothing_observed_says_nothing(self):
        self.assertIsNone(mp.quota_line({}))
        self.assertIsNone(mp.quota_line({"quota": {"remaining": None}}))

    def test_budget_and_reset_are_described(self):
        reset = int(time.time()) + 620
        line = mp.quota_line({"quota": {"limit": 60, "remaining": 12, "reset": reset},
                              "stats": {"charged": 46, "not_modified": 3,
                                        "charged_not_modified": 3}})
        self.assertIn("budget 12/60", line)
        self.assertIn("resets", line)
        self.assertIn("in 10m", line)
        self.assertIn("46 charged", line)
        self.assertIn("3 not-modified", line)
        self.assertIn("3 of those 304s charged", line)

    def test_authenticated_304s_are_not_called_charged(self):
        line = mp.quota_line({"quota": {"limit": 5000, "remaining": 4900},
                              "stats": {"charged": 0, "not_modified": 100,
                                        "charged_not_modified": 0}})
        self.assertIn("100 not-modified", line)
        self.assertNotIn("charged", line)

    def test_exhausted_budget_names_the_reset_and_the_alternatives(self):
        reset = int(time.time()) + 1800
        gh = mp.GitHub(None)
        hint = gh._budget_hint(_headers({"X-RateLimit-Reset": str(reset)}))
        self.assertIn("rate limit", hint)
        self.assertIn("60 per hour", hint)
        self.assertIn("resets at", hint)
        self.assertIn("--backend git", hint)

        token_hint = mp.GitHub("tkn")._budget_hint(
            _headers({"X-RateLimit-Reset": str(reset)}))
        self.assertIn("5,000", token_hint)
        self.assertNotIn("--backend git", token_hint,
                         "a token is already set, so the token is not the fix")


if __name__ == "__main__":
    unittest.main(verbosity=1)
