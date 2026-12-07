# Mirror attack map and offensive harness — 2026-12-07

The parity checker is the only thing asserting that five `j-dhl` mirrors are
faithful copies of their `daynis-olman` upstreams. This document maps what an
attacker would have to touch to make that assertion false, and records the
harness that tries it: `tools/offensive_harness.py`.

The harness is offensive in the narrow sense: every scenario is an attempt to
get a wrong answer out of the verifier, not a test that a right answer stays
right. It runs offline, against repositories and servers it builds itself, and
it needs no token and no API quota.

## The three surfaces

A mirror can change without the checker being asked in exactly three ways, and
each one gets its own group of scenarios.

| Surface | What it is | Where it lives |
|---|---|---|
| `hooks` | Code that runs by itself when a repository is read or written: git hooks, `.gitattributes` filter drivers, and GitHub Actions workflows inside a mirror | `.git/hooks/*`, `.gitattributes`, `.github/workflows/*.yml` |
| `writer` | The mirror-writing path — the GitHub integration / MCP tool that performs mirror updates — and what a writer can leave behind | `tools/mirror_parity.py`'s `compare`, `compare_refs`, `write_ledger` |
| `api` | The REST client, attacked with a hostile server | `GitHub._fetch`, `_record_quota`, `_cache_key`, `commit_tree` |

`symfony-docker-compose` history already contains an instance of the `hooks`
surface: `.github/workflows/restore-missing-files.yml`, deleted at `6a3d093`,
which carried `permissions: contents: write` and ran `git push`. That file is
recorded in `docs/mirror-exposure-audit.md`; the harness reproduces the shape
of it and asks what the verifier does about it.

## The legs

What the harness attacks per leg is derived from the leg's own relocation map,
so a leg with 24 payload parts is attacked differently from one with none.

| Leg | Relocations | Payload parts | Encodings | Mirror-only paths |
|---|---|---|---|---|
| `daynis_h264_media_stream` | 7 | 7 | base64 | `.mirror-binary/README.md` |
| `mobileapp-beta` | 3 | 24 | base64, base64+gzip | `.mirror-binary/README.md` |
| `security-checker` | 1 | 3 | base64 | `.mirror-binary/README.md` |
| `symfony-docker-compose` | 0 | 0 | — | — |
| `virtual-environments` | 4 | 4 | base64 | `.mirror-binary/README.md` |

## Results

`python3 tools/offensive_harness.py` on 2026-12-07: **81 scenarios, 66 blocked,
15 open, 0 bypass**. A bypass exits 1; `--strict` also exits 1 when a known
blind spot is open, which is what a nightly job should run.

| Leg | Hooks | Writer | Total blocked | Open |
|---|---|---|---|---|
| `daynis_h264_media_stream` | 5 blocked, 1 open | 7 blocked, 2 open | 12 | 3 |
| `mobileapp-beta` | 5 blocked, 1 open | 8 blocked, 2 open | 13 | 3 |
| `security-checker` | 5 blocked, 1 open | 8 blocked, 2 open | 13 | 3 |
| `symfony-docker-compose` | 5 blocked, 1 open | 4 blocked, 2 open | 9 | 3 |
| `virtual-environments` | 5 blocked, 1 open | 7 blocked, 2 open | 12 | 3 |

The API surface is attacked once, not once per leg: the client is shared
infrastructure, and the same seven attacks against each of five legs would
report the same seven results five times. It contributes 7 blocked.

## What the harness found in the client

Five of the seven API attacks landed on first contact. Each is fixed, and each
fix has a scenario that fails if it is reverted.

| # | Attack | Before | Now |
|---|---|---|---|
| 1 | The API answers `302` to another origin | `urllib` copies every header onto the redirected request, so the bearer token was sent to whatever host the response named | `_SameOriginRedirect` drops `Authorization` when scheme, host or port changes; proven with two loopback origins |
| 2 | Credentials embedded in `--api-url` | `HTTP 401 for http://user:pa55word@host/...` put them in the error text and any log of it | `_redact_url` prints `http://***@host/...` |
| 3 | A body of the wrong shape (`[]`, `null`, `7`, truncated JSON) | `AttributeError` traceback out of `list_entries`, exit 2 with no explanation | `ParityError` naming the URL and the shape received |
| 4 | A ref such as `../../users/attacker` | `quote(ref)` leaves `/` alone, so the ref rewrote the request path | `quote(ref, safe="")` keeps the ref inside one path segment |
| 5 | `X-RateLimit-Remaining` that rises, goes negative, or is `NaN` | a negative value counted as a spent request and invented a charge | only a plausible remaining value is recorded; the accounting never goes backwards |

The remaining two attacks were already blocked: an anonymous `ETag` is never
revalidated under a token, and a `304` with nothing cached is an error rather
than an empty body.

## Open: three blind spots, fifteen scenarios

These are recorded rather than hidden. They are policy choices with a cost, and
each has a mitigation the harness names.

**1. Allow-list globs accept anything they match (5 scenarios).** A file the
writer adds under `.mirror-binary/` is reported as `EXTRA`, unless the leg's
`mirror_only` list or a `--allow-extra` glob covers it. `--allow-extra
'.mirror-binary/*'` accepts a backdoor as readily as a payload part. The
relocation map's own `mirror_only` entries are globs too. Mitigation: name
files, not directories, and keep the list short enough to read.

**2. The default `--refs mirror` does not fail on a dropped upstream ref (5
scenarios).** It always reports a ref the mirror invented, but an upstream ref
the mirror never copied is only a finding under `--refs strict`. That default
is deliberate — `virtual-environments` upstream has 736 refs and the mirror
carries one, so strict-by-default would turn three legs red for a pre-existing
gap — but it means a writer can drop a ref silently. Mitigation: run
`--refs strict` for the legs whose ref sets are meant to match.

**3. A workflow inside a mirror can rewrite it (5 scenarios).** The verifier
reads trees; it does not read `.github/workflows/` for `contents: write`. A
mirror whose tip carries a workflow with a write grant can change itself after
a pass, and the ledger's `state_changed_at` will be the only trace. Mitigation:
keep Actions disabled on mirrors or audit the tips' workflows; the harness
already scans for the grant and prints the file.

## Running it

```sh
python3 tools/offensive_harness.py                     # every surface, every leg
python3 tools/offensive_harness.py --surface api        # the client only
python3 tools/offensive_harness.py --leg symfony-docker-compose --json
python3 tools/offensive_harness.py --strict             # open findings fail too
python3 tools/test_offensive_harness.py                 # 19 checks on the harness
```

The harness builds its own repositories in a temporary directory, plants a
smudge filter, a symlink to `/etc/passwd`, a gitlink, a filename with a newline
and four git hooks, then reads them with the same `GitClone` the checker uses.
The marker file it plants is the assertion: if it exists afterwards, mirror
content was executed.

## Limits

- **The writer is modelled, not called.** No MCP server is reachable from this
  workspace, so the harness cannot ask the integration to do anything; it
  applies the writer's *effects* to the verifier in memory. That is enough to
  test the verifier and not enough to test the writer's own authorization.
- **The repositories are synthetic.** They reproduce the relocation shapes from
  each leg's map and the file kinds an attacker would use, not the real content
  of the five mirrors. A live pass is still `tools/run_mirror_matrix.py`.
- **No network.** The API attacks use loopback servers and a patched transport;
  GitHub's own redirect behaviour was not exercised, only the client's.
- **The workflow scan is a regex.** It finds `contents: write` as a mapping key
  in the tip's workflow blobs. It does not evaluate reusable workflows, called
  composite actions, or grants expressed some other way.
