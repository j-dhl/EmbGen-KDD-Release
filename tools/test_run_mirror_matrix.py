#!/usr/bin/env python3
"""Offline tests for the matrix runner's ledger handling.

The runner shells out to the checker, so the end-to-end case points it at a
stub script that prints the same report shape and records its argv. Nothing
here touches the network or the real repositories.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import run_mirror_matrix as rr
import mirror_parity as mp


REPORT_MATCH = """\
backend   git  (anonymous git, no API requests)
upstream  daynis-olman/thing@main  commit=aaaaaaaa tree=bbbbbbbb entries=4
mirror    j-dhl/thing@main  commit=cccccccc tree=dddddddd entries=5
relocations 2

RESULT: PARITY (no content or mode differences)
"""

REPORT_MOVED = """\
backend   api
upstream  daynis-olman/thing@main  commit=eeeeeeee tree=ffffffff entries=6
mirror    j-dhl/thing@main  commit=cccccccc tree=dddddddd entries=5
relocations 2

CONTENT   some/file  upstream=11111111 mirror=22222222

RESULT: MISMATCH (1 finding(s): content=1)
"""


def entry(upstream: str, mirror: str, when: str = "2026-12-07") -> dict:
    return {
        "state_changed_at": when,
        "upstream": {"commit": upstream},
        "mirror": {"commit": mirror},
        "result": "parity",
    }


class LedgerNoteTest(unittest.TestCase):
    def test_no_recorded_entry_says_nothing(self):
        self.assertIsNone(rr.ledger_note(None, "aaaaaaaa", "cccccccc"))

    def test_missing_commit_prefixes_say_nothing(self):
        self.assertIsNone(rr.ledger_note(entry("a" * 40, "c" * 40), None, "cccccccc"))

    def test_nothing_moved(self):
        note = rr.ledger_note(entry("a" * 40, "c" * 40), "aaaaaaaa", "cccccccc")
        self.assertEqual(note, "unchanged since 2026-12-07")

    def test_last_seen_gives_the_date_only_anchor_a_time(self):
        note = rr.ledger_note(entry("a" * 40, "c" * 40), "aaaaaaaa", "cccccccc",
                              "2026-12-08T04:11:09Z")
        self.assertEqual(
            note,
            "unchanged since 2026-12-07 (last verified 2026-12-08T04:11:09Z)")

    def test_last_seen_matching_the_anchor_is_not_repeated(self):
        note = rr.ledger_note(entry("a" * 40, "c" * 40, when="2026-12-07T00:00:00Z"),
                              "aaaaaaaa", "cccccccc", "2026-12-07T00:00:00Z")
        self.assertEqual(note, "unchanged since 2026-12-07T00:00:00Z")

    def test_last_seen_appears_on_drift_notes_too(self):
        note = rr.ledger_note(entry("a" * 40, "c" * 40), "eeeeeeee", "cccccccc",
                              "2026-12-08T04:11:09Z")
        self.assertIn("upstream advanced since 2026-12-07 (last verified ", note)

    def test_legacy_checked_at_is_still_read_as_the_anchor(self):
        legacy = {"checked_at": "2026-12-07", "upstream": {"commit": "a" * 40},
                  "mirror": {"commit": "c" * 40}}
        note = rr.ledger_note(legacy, "aaaaaaaa", "cccccccc")
        self.assertEqual(note, "unchanged since 2026-12-07")

    def test_upstream_moved_alone_is_staleness(self):
        note = rr.ledger_note(entry("a" * 40, "c" * 40), "eeeeeeee", "cccccccc")
        self.assertIn("upstream advanced since 2026-12-07", note)
        self.assertIn("staleness, not mirror drift", note)

    def test_mirror_moved_alone_is_drift(self):
        note = rr.ledger_note(entry("a" * 40, "c" * 40), "aaaaaaaa", "12345678")
        self.assertIn("mirror changed under a fixed upstream", note)
        self.assertIn("mirror drift", note)

    def test_both_moved_is_unattributable(self):
        note = rr.ledger_note(entry("a" * 40, "c" * 40), "eeeeeeee", "12345678")
        self.assertIn("both moved", note)
        self.assertIn("cannot be attributed", note)


class CommitPrefixTest(unittest.TestCase):
    def test_prefixes_are_read_per_side(self):
        prefixes = rr.commit_prefixes(REPORT_MOVED)
        self.assertEqual(prefixes, {"upstream": "eeeeeeee", "mirror": "cccccccc"})

    def test_no_report_yields_nothing(self):
        self.assertEqual(rr.commit_prefixes(""), {})


class BackendReportTest(unittest.TestCase):
    def test_backend_line_is_read_from_the_report(self):
        self.assertEqual(rr.backend_of(REPORT_MATCH), "git")
        self.assertEqual(rr.backend_of(REPORT_MOVED), "api")

    def test_missing_backend_line_is_none(self):
        self.assertIsNone(rr.backend_of("RESULT: PARITY (no content or mode differences)"))


class RunnerEndToEndTest(unittest.TestCase):
    """Point the runner at a stub checker and watch what it does with the ledger."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = self.tmp.name
        self.stub = os.path.join(self.dir, "stub_checker.py")
        self.argv_log = os.path.join(self.dir, "argv.json")
        self.matrix = os.path.join(self.dir, "matrix.json")
        self.ledger = os.path.join(self.dir, "ledger.json")

        self._write_stub(REPORT_MATCH)
        with open(self.matrix, "w", encoding="utf-8") as handle:
            json.dump({"legs": [{"name": "thing",
                                 "upstream": "daynis-olman/thing@main",
                                 "mirror": "j-dhl/thing@main"}]}, handle)

        self.original_checker = rr.CHECKER
        rr.CHECKER = self.stub
        self.addCleanup(setattr, rr, "CHECKER", self.original_checker)

    def _write_stub(self, report: str, last_seen: str | None = None,
                    exit_code: int = 0) -> None:
        body = ["import json, sys",
                f"open({self.argv_log!r}, 'w').write(json.dumps(sys.argv))"]
        if last_seen is not None:
            body += [
                "seen = sys.argv[sys.argv.index('--seen') + 1]",
                "key = sys.argv[sys.argv.index('--ledger-key') + 1]",
                "try:",
                "    data = json.load(open(seen))",
                "except Exception:",
                "    data = {'legs': {}}",
                f"data.setdefault('legs', {{}})[key] = {{'last_seen': {last_seen!r}}}",
                "json.dump(data, open(seen, 'w'))",
            ]
        body += [f"sys.stdout.write({report!r})", f"sys.exit({exit_code})"]
        with open(self.stub, "w", encoding="utf-8") as handle:
            handle.write("\n".join(body) + "\n")
        os.chmod(self.stub, os.stat(self.stub).st_mode | stat.S_IEXEC)

    def _run(self, *extra: str) -> str:
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = rr.main(["--matrix", self.matrix, "--ledger", self.ledger, *extra])
        self.assertEqual(code, 0)
        return buf.getvalue()

    def test_ledger_path_and_key_are_passed_to_the_checker(self):
        self._run()
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertIn("--ledger", argv)
        self.assertEqual(argv[argv.index("--ledger") + 1], self.ledger)
        self.assertEqual(argv[argv.index("--ledger-key") + 1], "thing")

    def test_recorded_state_is_compared_and_reported(self):
        with open(self.ledger, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": entry("a" * 40, "c" * 40)}}, handle)
        output = self._run()
        self.assertIn("ledger: unchanged since 2026-12-07", output)

    def test_moved_upstream_is_called_staleness(self):
        self._write_stub(REPORT_MOVED)
        with open(self.ledger, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": entry("a" * 40, "c" * 40)}}, handle)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rr.main(["--matrix", self.matrix, "--ledger", self.ledger])
        self.assertIn("differences are staleness, not mirror drift", buf.getvalue())

    def test_backend_is_forwarded_to_the_checker(self):
        self._run("--backend", "git")
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertEqual(argv[argv.index("--backend") + 1], "git",
                         "the quota-free backend must reach every leg")

    def test_backend_defaults_to_auto(self):
        self._run()
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertEqual(argv[argv.index("--backend") + 1], "auto")

    def test_refs_mode_reaches_the_checker_and_defaults_to_mirror(self):
        self._run()
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertEqual(argv[argv.index("--refs") + 1], "mirror")

        self._run("--refs", "strict")
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertEqual(argv[argv.index("--refs") + 1], "strict")

    def test_allow_refs_from_the_matrix_are_forwarded(self):
        with open(self.matrix, "w", encoding="utf-8") as handle:
            json.dump({"legs": [{"name": "thing",
                                 "upstream": "daynis-olman/thing@main",
                                 "mirror": "j-dhl/thing@main",
                                 "allow_refs": ["refs/tags/*"]}]}, handle)
        self._run()
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertEqual(argv[argv.index("--allow-ref") + 1], "refs/tags/*",
                         "a leg's known ref differences must reach the checker")

    def test_cache_path_reaches_every_leg_and_can_be_switched_off(self):
        self._run()
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertEqual(argv[argv.index("--cache") + 1], rr.DEFAULT_CACHE,
                         "legs share one cache so a repeat pass can revalidate")

        self._run("--no-cache")
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertNotIn("--cache", argv)

    def test_quota_line_from_a_leg_is_surfaced(self):
        self._write_stub("backend   api\nupstream  daynis-olman/thing@main  "
                         "commit=aaaaaaaa tree=bbbbbbbb entries=4\n"
                         "mirror    j-dhl/thing@main  commit=cccccccc tree=dddddddd "
                         "entries=5\n"
                         "quota     budget 12/60  resets 04:00:00Z (in 12m)  48 charged\n"
                         "\nRESULT: PARITY (no content or mode differences)\n")
        output = self._run("--backend", "api")
        self.assertIn("quota: budget 12/60", output,
                      "the spent budget must be visible in the matrix output")

    def test_backend_is_reported_for_each_leg(self):
        output = self._run()
        self.assertIn("backend=git", output)
        self.assertIn("backends: 1 git, 0 api", output)

    def test_auto_fallback_to_the_api_is_flagged(self):
        self._write_stub(REPORT_MOVED)
        output = self._run()
        self.assertIn("backend=api", output)
        self.assertIn("fell back to the REST API", output,
                      "a silent fallback would start spending quota again")

    def test_explicit_api_backend_is_not_flagged(self):
        self._write_stub(REPORT_MOVED)
        output = self._run("--backend", "api")
        self.assertIn("backend=api", output)
        self.assertNotIn("fell back to the REST API", output,
                         "asking for the API is not a fallback")

    def test_backend_reaches_the_summary_json(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rr.main(["--matrix", self.matrix, "--no-ledger", "--json"])
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["legs"][0]["backend"], "git")

    def test_seen_path_is_passed_to_the_checker(self):
        self._run()
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertIn("--seen", argv)
        self.assertEqual(argv[argv.index("--seen") + 1], rr.DEFAULT_SEEN)

    def test_last_seen_appears_in_the_ledger_note(self):
        seen_path = os.path.join(self.dir, "seen.json")
        with open(seen_path, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": {"last_seen": "2026-12-08T04:11:09Z"}}},
                      handle)
        with open(self.ledger, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": entry("a" * 40, "c" * 40)}}, handle)

        output = self._run("--seen", seen_path)

        self.assertIn("unchanged since 2026-12-07 "
                      "(last verified 2026-12-08T04:11:09Z)", output)

    def test_passing_leg_reports_the_time_it_just_wrote(self):
        # The stub stands in for the checker: it writes the seen file and then
        # reports parity, so the note must show the new time, not the old one.
        self._write_stub(REPORT_MATCH, last_seen="2026-12-08T06:30:00Z")
        seen_path = os.path.join(self.dir, "seen.json")
        with open(seen_path, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": {"last_seen": "2026-12-07T00:00:01Z"}}},
                      handle)
        with open(self.ledger, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": entry("a" * 40, "c" * 40)}}, handle)

        output = self._run("--seen", seen_path)

        self.assertIn("(last verified 2026-12-08T06:30:00Z)", output)
        self.assertNotIn("2026-12-07T00:00:01Z", output,
                         "this run's verification must not report the previous one")

    def test_first_run_after_a_fresh_clone_still_shows_a_time(self):
        self._write_stub(REPORT_MATCH, last_seen="2026-12-08T06:30:00Z")
        seen_path = os.path.join(self.dir, "never-written.json")
        with open(self.ledger, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": entry("a" * 40, "c" * 40)}}, handle)

        output = self._run("--seen", seen_path)

        self.assertIn("(last verified 2026-12-08T06:30:00Z)", output,
                      "a leg that just passed has a time even with no prior record")

    def test_failing_leg_still_reports_the_last_successful_verification(self):
        self._write_stub(REPORT_MOVED, exit_code=1)   # writes no seen record
        seen_path = os.path.join(self.dir, "seen.json")
        with open(seen_path, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": {"last_seen": "2026-12-07T00:00:01Z"}}},
                      handle)
        with open(self.ledger, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": entry("a" * 40, "c" * 40)}}, handle)

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = rr.main(["--matrix", self.matrix, "--ledger", self.ledger,
                            "--seen", seen_path])

        self.assertEqual(code, 1)
        self.assertIn("(last verified 2026-12-07T00:00:01Z)", buf.getvalue(),
                      "a failure did not verify anything, so the last success stands")

    def test_no_ledger_disables_the_flag_entirely(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rr.main(["--matrix", self.matrix, "--no-ledger"])
        with open(self.argv_log, "r", encoding="utf-8") as handle:
            argv = json.load(handle)
        self.assertNotIn("--ledger", argv)
        self.assertNotIn("--seen", argv,
                         "no state tracking means no state record either")
        self.assertNotIn("ledger:", buf.getvalue())


class SeenWriteTest(unittest.TestCase):
    """The last-seen record is written every pass, unlike the ledger."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "seen.json")

    def _seen(self, key: str = "thing") -> dict:
        mp.write_seen(self.path, key, {"commit": "a" * 40}, {"commit": "c" * 40})
        with open(self.path, "r", encoding="utf-8") as handle:
            return json.load(handle)["legs"][key]

    def test_records_a_full_timestamp_and_both_commits(self):
        record = self._seen()
        self.assertEqual(record["upstream"], "a" * 40)
        self.assertEqual(record["mirror"], "c" * 40)
        self.assertRegex(record["last_seen"],
                         r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")

    def test_a_second_pass_rewrites_it_and_keeps_other_legs(self):
        first = self._seen("one")["last_seen"]
        self._seen("two")
        again = self._seen("one")["last_seen"]
        with open(self.path, "r", encoding="utf-8") as handle:
            legs = json.load(handle)["legs"]
        self.assertEqual(sorted(legs), ["one", "two"])
        self.assertGreaterEqual(again, first)

    def test_corrupt_file_is_replaced_not_fatal(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("{")
        self.assertEqual(self._seen()["mirror"], "c" * 40)


class LedgerWriteTest(unittest.TestCase):
    """The checker owns the write, so the record carries full SHAs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "ledger.json")

    def _write(self, key: str = "thing", upstream: str = "a" * 40,
               mirror: str = "c" * 40, relocations: int = 2) -> bool:
        return mp.write_ledger(
            self.path, key, "daynis-olman/thing",
            {"ref": "main", "commit": upstream, "tree": "b" * 40},
            "j-dhl/thing",
            {"ref": "main", "commit": mirror, "tree": "d" * 40},
            relocations)

    def _body(self) -> str:
        with open(self.path, "r", encoding="utf-8") as handle:
            return handle.read()

    def _age(self, seconds: float = 946684800.0) -> None:
        """Pin the mtime to a fixed past value so a rewrite cannot hide."""
        os.utime(self.path, (seconds, seconds))

    def _read(self) -> dict:
        with open(self.path, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def test_entry_carries_full_shas_and_a_timestamp(self):
        self._write()
        record = self._read()["legs"]["thing"]
        self.assertEqual(record["result"], "parity")
        self.assertEqual(record["relocations"], 2)
        self.assertEqual(record["upstream"]["commit"], "a" * 40)
        self.assertEqual(record["upstream"]["tree"], "b" * 40)
        self.assertEqual(record["mirror"]["commit"], "c" * 40)
        self.assertEqual(record["mirror"]["tree"], "d" * 40)
        self.assertNotIn("expected_tree", record,
                         "the mirror tree must not be dressed up as a second anchor")
        self.assertNotIn("checked_at", record,
                         "the tracked time is the state change, not the last look")
        self.assertTrue(record["state_changed_at"].endswith("Z"),
                        record["state_changed_at"])

    def test_writing_one_leg_keeps_the_others(self):
        self._write("one")
        self._write("two", upstream="e" * 40)
        legs = self._read()["legs"]
        self.assertEqual(sorted(legs), ["one", "two"])
        self.assertEqual(legs["two"]["upstream"]["commit"], "e" * 40)

    def test_rewriting_a_leg_replaces_its_entry(self):
        self._write("one", mirror="c" * 40)
        self._write("one", mirror="f" * 40)
        legs = self._read()["legs"]
        self.assertEqual(legs["one"]["mirror"]["commit"], "f" * 40)
        self.assertEqual(legs["one"]["mirror"]["tree"], "d" * 40)

    def test_unchanged_state_leaves_the_file_untouched(self):
        self.assertTrue(self._write(), "the first record must be written")
        body = self._body()
        self._age()

        self.assertFalse(self._write(), "re-verifying the same state must not write")

        self.assertEqual(self._body(), body, "the ledger must stay byte-identical")
        self.assertEqual(os.stat(self.path).st_mtime, 946684800.0,
                         "an unchanged entry must not even be rewritten in place")

    def test_state_changed_at_survives_an_unchanged_recheck(self):
        self._write()
        before = self._read()["legs"]["thing"]["state_changed_at"]
        self._write()
        self.assertEqual(self._read()["legs"]["thing"]["state_changed_at"], before)

    def test_upstream_advance_rewrites(self):
        self._write()
        self.assertTrue(self._write(upstream="e" * 40))
        record = self._read()["legs"]["thing"]
        self.assertEqual(record["upstream"]["commit"], "e" * 40)
        self.assertEqual(record["mirror"]["commit"], "c" * 40)

    def test_mirror_advance_rewrites(self):
        self._write()
        self.assertTrue(self._write(mirror="f" * 40))
        self.assertEqual(self._read()["legs"]["thing"]["mirror"]["commit"], "f" * 40)

    def test_relocation_count_change_rewrites(self):
        self._write(relocations=2)
        self.assertTrue(self._write(relocations=3))
        self.assertEqual(self._read()["legs"]["thing"]["relocations"], 3)

    def test_ref_change_rewrites(self):
        self._write()
        data = self._read()
        data["legs"]["thing"]["upstream"]["ref"] = "master"
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(data, handle)

        self.assertTrue(self._write(), "a different ref is a different state")
        self.assertEqual(self._read()["legs"]["thing"]["upstream"]["ref"], "main")

    def test_entry_without_state_fields_is_replaced(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump({"legs": {"thing": {"checked_at": "2026-12-07"}}}, handle)
        self.assertTrue(self._write(), "an unusable entry cannot count as unchanged")
        self.assertEqual(self._read()["legs"]["thing"]["upstream"]["commit"], "a" * 40)

    def test_legacy_expected_tree_does_not_force_a_rewrite(self):
        # Ledgers written before the field was dropped still carry it. It no
        # longer describes state, so it must not trigger churn on its own.
        legacy = {"legs": {"thing": {
            "checked_at": "2026-12-07",
            "expected_tree": "d" * 40,
            "relocations": 2,
            "result": "parity",
            "upstream": {"repo": "daynis-olman/thing", "ref": "main",
                         "commit": "a" * 40, "tree": "b" * 40},
            "mirror": {"repo": "j-dhl/thing", "ref": "main",
                       "commit": "c" * 40, "tree": "d" * 40}}}}
        with open(self.path, "w", encoding="utf-8") as handle:
            json.dump(legacy, handle)
        self._age()

        self.assertFalse(self._write(), "an unchanged leg must not be rewritten")
        self.assertEqual(os.stat(self.path).st_mtime, 946684800.0)

    def test_corrupt_ledger_is_replaced_not_fatal(self):
        with open(self.path, "w", encoding="utf-8") as handle:
            handle.write("{")
        self._write()
        self.assertEqual(sorted(self._read()["legs"]), ["thing"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
