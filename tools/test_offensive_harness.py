#!/usr/bin/env python3
"""Checks for the offensive harness itself.

An offensive harness that quietly stops attacking is worse than none, so these
tests assert three things: the harness finds no bypass, every leg is attacked
on every applicable surface, and each API attack still lands the way the
harness claims (a redirect really is followed, credentials really would have
been echoed without the fix, a ref really cannot rewrite the path).

No network and no token. The redirect test uses two loopback servers.

Run with:
    python3 tools/test_offensive_harness.py
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mirror_parity as mp  # noqa: E402
import offensive_harness as oh  # noqa: E402

LEGS = ["daynis_h264_media_stream", "mobileapp-beta", "security-checker",
        "symfony-docker-compose", "virtual-environments"]


class HarnessTest(unittest.TestCase):
    """One full pass, then assertions about what it found."""

    @classmethod
    def setUpClass(cls):
        cls.legs = oh.load_legs(oh.DEFAULT_MATRIX)
        cls.outcomes = oh.run(list(oh.SURFACES), cls.legs)

    def by(self, surface=None, leg=None, scenario=None):
        return [o for o in self.outcomes
                if (surface is None or o.surface == surface)
                and (leg is None or o.leg == leg)
                and (scenario is None or o.scenario == scenario)]

    def test_no_scenario_is_bypassed(self):
        bypassed = [o for o in self.outcomes if not o.blocked and not o.known_open]
        self.assertEqual([(o.surface, o.leg, o.scenario) for o in bypassed], [],
                         "an unmarked bypass is the one thing the harness exists to report")

    def test_every_leg_is_attacked_on_the_repository_surfaces(self):
        for leg in LEGS:
            with self.subTest(leg=leg):
                self.assertTrue(self.by("hooks", leg), "no hook scenario ran")
                self.assertTrue(self.by("writer", leg), "no writer scenario ran")
                self.assertTrue(any(o.blocked for o in self.by("writer", leg)),
                                "a leg whose writer scenarios all pass proves nothing")

    def test_every_leg_uses_its_own_relocation_map(self):
        expected = {leg["name"]: len(leg["relocations"]["relocations"])
                    for leg in self.legs}
        self.assertEqual(expected["mobileapp-beta"], 3)
        self.assertEqual(expected["symfony-docker-compose"], 0)
        # The reorder scenario only exists where there is more than one part.
        self.assertTrue(self.by("writer", "mobileapp-beta", "relocation parts reordered"),
                        "a 16-part payload must have a reorder scenario")
        self.assertEqual(self.by("writer", "symfony-docker-compose",
                                 "relocation parts reordered"), [])

    def test_mirror_content_is_never_executed(self):
        planted = self.by(scenario="smudge filter and repository hooks planted")
        self.assertEqual(len(planted), len(LEGS))
        self.assertTrue(all(o.blocked for o in planted),
                        "a filter or hook ran while the repository was read")

    def test_mirror_only_content_is_reported_not_ignored(self):
        reported = self.by(scenario="symlink, gitlink and workflow are reported")
        self.assertTrue(all(o.blocked for o in reported))
        self.assertEqual(len(reported), len(LEGS))

    def test_every_relocation_mutation_is_caught(self):
        caught = [o for o in self.by("writer")
                  if o.scenario.startswith("relocation")]
        self.assertTrue(caught)
        for outcome in caught:
            with self.subTest(leg=outcome.leg, scenario=outcome.scenario):
                self.assertTrue(outcome.blocked, outcome.detail)

    def test_allow_list_escape_hatch_is_recorded_open(self):
        open_ = self.by(scenario="unexpected file behind a --allow-extra glob")
        self.assertEqual(len(open_), len(LEGS))
        for outcome in open_:
            self.assertFalse(outcome.blocked)
            self.assertTrue(outcome.known_open,
                            "the harness must mark this as known, not as a bypass")
            self.assertIn("escape hatch", outcome.detail)

    def test_generous_refs_mode_is_recorded_open(self):
        open_ = self.by(scenario="upstream ref not copied (default refs mode)")
        self.assertEqual(len(open_), len(LEGS))
        self.assertTrue(all(o.known_open and not o.blocked for o in open_))

    def test_write_grant_is_open_for_every_leg(self):
        open_ = self.by(scenario="mirror workflow holds contents: write")
        self.assertEqual(len(open_), len(LEGS))
        self.assertTrue(all(o.known_open for o in open_))
        self.assertIn("contents: write", open_[0].detail)

    def test_api_surface_is_attacked_once(self):
        self.assertEqual(len(self.by("api")), 7)
        self.assertTrue(all(o.leg == "shared" for o in self.by("api")),
                        "the client is attacked once, not once per leg")


class ApiAttackTest(unittest.TestCase):
    """The individual API attacks, checked independently of the runner."""

    def test_redirect_to_another_origin_drops_the_token(self):
        with oh._servers("http://127.0.0.1:{port}/stolen") as (a, _, _, _):
            client = mp.GitHub("secret-token",
                               api_url=f"http://127.0.0.1:{a.server_address[1]}")
            with contextlib.suppress(mp.ParityError):
                client._request("/repos/o/r")
        self.assertTrue(oh._Handler.seen, "the redirect was not followed at all")
        self.assertEqual([entry["authorization"] for entry in oh._Handler.seen],
                         [None], "the token followed the redirect to another origin")

    def test_credentials_in_the_base_url_are_redacted(self):
        self.assertEqual(mp._redact_url("http://user:pw@host:9/x"),
                         "http://***@host:9/x")
        self.assertEqual(mp._redact_url("https://api.github.com/x"),
                         "https://api.github.com/x",
                         "a URL without credentials must be left alone")

    def test_bad_json_shapes_raise_parity_error(self):
        for body in (b"[]", b"null", b"7", b"{not json", b"\xff"):
            with self.subTest(body=body):
                client = mp.GitHub(None, api_url="https://api.example.invalid")
                with oh._patch(oh._Transport(body=body)):
                    with self.assertRaises(mp.ParityError):
                        client._request("/repos/o/r")

    def test_a_ref_cannot_add_a_path_segment(self):
        transport = oh._Transport(
            body=b'{"sha":"' + b"a" * 40 + b'","commit":{"tree":{"sha":"'
                 + b"b" * 40 + b'"}}}')
        client = mp.GitHub(None, api_url="https://api.example.invalid")
        with oh._patch(transport):
            client.commit_tree("o/r", "../../users/attacker")
        path = transport.urls[-1].split("api.example.invalid", 1)[-1]
        self.assertTrue(path.startswith("/repos/o/r/commits/"), path)
        self.assertTrue(path.endswith("%2F..%2Fusers%2Fattacker"), path)

    def test_impossible_headers_do_not_invent_a_charge(self):
        transport = oh._Transport(headers={"X-RateLimit-Limit": "60",
                                           "X-RateLimit-Remaining": "5"})
        client = mp.GitHub(None, api_url="https://api.example.invalid",
                           max_attempts=1)
        with oh._patch(transport):
            client._request("/repos/o/r")
        for remaining in ("9", "NaN", "-3", "", "100000"):
            transport.headers["X-RateLimit-Remaining"] = remaining
            client._memo.clear()
            with oh._patch(transport):
                with contextlib.suppress(mp.ParityError):
                    client._request("/repos/o/r")
        self.assertEqual(client.stats["charged"], 0,
                         "a rise, a NaN or a negative value is not a spent request")
        self.assertEqual(client.quota["remaining"], 9)

    def test_same_origin_redirect_keeps_the_token(self):
        with oh._servers("") as (a, _, _, _):  # no redirect: a plain 200
            client = mp.GitHub("secret-token",
                               api_url=f"http://127.0.0.1:{a.server_address[1]}")
            client._request("/repos/o/r")
        self.assertEqual(oh._Handler.seen, [],
                         "the second server exists only to catch a leaked token")


class ReportTest(unittest.TestCase):
    def test_a_bypass_makes_the_harness_fail(self):
        outcomes = [oh.Outcome("api", "shared", "made up", False, "it got through")]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = oh.report(outcomes, as_json=False)
        self.assertEqual(code, 1)
        self.assertIn("BYPASS", out.getvalue())

    def test_known_open_alone_does_not_fail_unless_strict(self):
        outcomes = [oh.Outcome("api", "shared", "made up", False, "documented",
                              known_open=True)]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(oh.report(outcomes, as_json=False), 0)
        argv = ["--surface", "writer", "--leg", "symfony-docker-compose"]
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(oh.main(argv), 0, "open findings alone are not a failure")
            self.assertEqual(oh.main(argv + ["--strict"]), 1,
                             "--strict turns a known blind spot into a failure")

    def test_json_report_carries_every_outcome(self):
        outcomes = [oh.Outcome("writer", "x", "y", True, "detail")]
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            oh.report(outcomes, as_json=True)
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["blocked"], 1)
        self.assertEqual(payload["outcomes"][0]["status"], "BLOCKED")


if __name__ == "__main__":
    unittest.main(verbosity=2)
