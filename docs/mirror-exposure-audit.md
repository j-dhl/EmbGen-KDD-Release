# Mirror exposure audit — 2026-12-07

Five repositories under `j-dhl` were changed from private to public on
2026-12-07: `daynis_h264_media_stream`, `mobileapp-beta`, `security-checker`,
`symfony-docker-compose` and `virtual-environments`. Making a repository public
publishes its **entire history**, not the tip, and nothing can be un-cloned once
it has been fetched. This document records what that visibility change exposed,
so the conclusion does not have to be re-derived from memory.

The audit was read-only. Nothing under any mirror was modified, no branch was
rewritten, and no secret was rotated as a result.

## Verdict

No live credential is readable in any of the five mirrors. One literal
password appears inside an upstream documentation screenshot
(`P@ssw0rd1`, below); it is an illustration of an ephemeral build VM, there is
no matching default in the code, and nothing here needs rotating. The two
deleted paths that remain fetchable by SHA are an empty file and a workflow
with no secret in it.

## Method

- Each mirror was cloned anonymously (`git clone --bare`), which needs no token
  and spends no API quota — the same path the checker now has as
  `--backend git`.
- Every object in each clone was scanned, not just the reachable tips:
  `git cat-file --batch-all-objects`, 663 blobs in total
  (8 + 8 + 116 + 60 + 471).
- All 15 `.mirror-binary/` payloads were decoded and scanned as plaintext
  (base64, three of them gzip). This matters: the mirroring scheme stores
  binary and oversized files as base64, so a plaintext scan of the repository
  cannot see their contents at all.
- Deleted paths across all history were listed and read; unreachable objects
  (`git fsck --unreachable`), LFS attributes and submodule entries were checked.
- All seven documentation screenshots were viewed directly, and the QR codes
  in `docs/banner.png` were decoded.
- Patterns: private-key blocks, AWS/GitHub/Slack/Stripe/OpenAI/Google key
  formats, JWTs, credential-bearing URLs, npm `_authToken`/`_password` and
  registry auth fields, plus credential-shaped filenames over the full history.

## Findings

| # | Repository | Where | What | Assessment |
|---|------------|-------|------|------------|
| 1 | `virtual-environments` | `docs/resources/vmCredentials.png` (tip and history, stored at `.mirror-binary/docs/resources/vmCredentials.png.b64`) | Screenshot of a Packer variable file in which every value is an `{{env …}}` reference except `"install_user": "installer"` and `"install_password": "P@ssw0rd1"` | Upstream's documentation illustration for an ephemeral Azure build VM. `install_password` and `vm_password` are declared without defaults in the Packer templates, so the literal is not a working credential. The only literal secret-shaped value in any image. Worth confirming it is not reused anywhere real. |
| 2 | `security-checker` | `README.md`, deleted in `ef0541d` | Blob `e69de29bb2d1d6434b8b29ae775ad8c2e48c5391`, 0 bytes — the canonical git empty blob | Nothing to recover. It is still fetchable by anyone who knows the SHA, and contains nothing. |
| 3 | `symfony-docker-compose` | `.github/workflows/restore-missing-files.yml`, deleted in `6a3d093` | Mirror-restore workflow with `permissions: contents: write` and a `git push`; no embedded secret | Removed from the tip; still readable in history. No workflow on any of the five tips carries a write grant. |
| 4 | `mobileapp-beta` | `.env.example` (tip and history) | `VITE_SHEET_ID=1aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789ABC` | 40-character alphabetical run, not the 44-character shape of a real Sheets ID. `VITE_`-prefixed values ship in the client bundle by design, and `docs/architecture.png` shows the real ID arriving from GitHub Secrets at build time. |
| 5 | `mobileapp-beta` | `docs/banner.png` QR codes | Decode to `https://daynis-olman.github.io/r/internal/{android,ios}` | Tokenless redirect links. No install key encoded. |
| 6 | all five | commit metadata | Every commit is authored `j-dhl <jdhlxyz@gmail.com>` | The public history now displays that address. No third-party addresses: upstream commits were flattened into mirror commits. |
| 7 | `virtual-environments` | `PLACEHOLDER_NEVER_USED`, deleted in `8773d51` | Text `.vscode/settings.json` | Benign placeholder. |

## Cleared

No private-key blocks, AWS/GitHub/Slack/Stripe/OpenAI/Google keys, JWTs,
credential-bearing URLs, npm auth tokens or registry credentials — in plaintext
or inside any decoded payload. No `.env`, key, keystore, `.netrc`, `.npmrc` or
credential file at any point in any history. No submodules, no LFS pointers, no
unreachable objects. The Azure portal screenshots
(`packerResourceGroup.png`, `resourceGroupName.png`) have the subscription name
and ID blacked out, and no file carries a personal home path — only CI container
paths such as `/Users/runner` and `/home/linuxbrew`.

## Limits

- Binary blobs were matched on byte patterns rather than OCR'd. The exception is
  the seven documentation images, which were read directly. App icons, favicons
  and the h264 fixture were pattern-scanned only.
- Forks, clones and caches of the five repositories cannot be enumerated
  (GitHub's network API only lists forks, and only for repositories that have
  any). Anything already fetched is outside anyone's control.

## Re-running the check

The checker can now read both sides with git alone, so this audit and the parity
matrix cost no API quota:

```sh
python3 tools/mirror_parity.py --backend git \
    --upstream daynis-olman/virtual-environments@main \
    --mirror j-dhl/virtual-environments@main \
    --relocations tools/relocations.virtual-environments.json

python3 tools/run_mirror_matrix.py --backend git   # every leg, zero API requests
```

`--backend auto` is the default: it tries the anonymous clone and falls back to
the REST API, which is the only route that can read a private repository (and
needs `GITHUB_TOKEN`).

## What would change this conclusion

A credential that is actually in use. If `P@ssw0rd1` from finding 1 is reused
for any live system, change it there; the mirror does not need editing, since
the file already existed upstream and the history is what it is. A real secret
in a mirror would need the opposite treatment: rotate first, then rewrite the
history, then decide on visibility — in that order, because rewriting history
does not remove copies that already exist.
