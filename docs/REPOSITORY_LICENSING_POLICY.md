# Repository Licensing and Provenance Policy

**Implementation:** `studio/backend/app/services/license_service.py`,
`dataset_service.py`, `api/repositories.py`  
**Verified by:** `test_unknown_license_requires_owner_review`,
`test_dataset_provenance` in `studio/backend/tests/test_acceptance.py`

## 1. Principle

A repository is eligible for dataset construction only when:

1. it finished processing with usable samples;
2. its licence decision is `approved`;
3. it is not excluded by the owner;
4. an owner approval reference exists for the dataset build.

No repository is silently treated as permissively licensed. Unknown,
ambiguous, missing, or non-allowlisted licences require a written owner
decision. The tool is not a legal adviser; detection is heuristic evidence, not
a legal conclusion.

## 2. Detection order

1. **Licence file** — first match among `LICENSE`, `LICENSE.md`, `LICENSE.txt`,
   `LICENCE*`, `COPYING*`, `LICENSE-MIT`, `LICENSE-APACHE` (case-insensitive).
   The raw bytes are copied to `studio/workspace/licenses/{repository_id}.txt`
   and hashed with SHA-256.
2. **Manifest declaration** — `package.json` `license`, or `license = "..."`
   in `pyproject.toml` / `Cargo.toml`. Used only when no licence file exists.
   These are marked pending because the actual text was not reviewed.
3. **None** — recorded as “No license detected” and treated as
   all-rights-reserved pending owner review.

Detection from text recognises:

- SPDX identifiers (`SPDX-License-Identifier:`), including simple `A or B`
  expressions;
- AGPL, LGPL, GPL, MPL 2.0, EPL 2.0, Apache 2.0, MIT, BSD-2-Clause,
  BSD-3-Clause, ISC, Unlicense, CC0-1.0, WTFPL.

## 3. Classification

| Class | Licence identifiers | Result |
| --- | --- | --- |
| Auto-approved allowlist | MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause, ISC, 0BSD, Unlicense, CC0-1.0, WTFPL | `license_status = approved`, `license_auto = true` |
| Recognised, review required | MPL-2.0, EPL-2.0, CDDL-1.0, Artistic-2.0, LGPL-2.1/3.0, GPL-2.0/3.0, AGPL-3.0, BSL-1.0; anything recognisable but not allowlisted | `pending`; repository enters `licence_review` |
| Unrecognised / missing / manifest-only | — | `pending`; repository enters `licence_review` |

The allowlist is intentionally narrow and lives in code. Extending it is a code
and policy change, not a UI toggle.

## 4. Owner decision

`POST /api/repositories/{repository_id}/license` with:

```json
{"decision": "approved | pending | rejected", "note": "..."}
```

Rules enforced by `classify_owner_decision`:

- only the three decisions are accepted;
- `approved` requires a non-empty written note (why this licence is acceptable
  for NYXO training);
- the decision, note, and timestamp are stored on the repository;
- `license_auto` is set to `false`, so no later reader mistakes the decision
  for automatic approval;
- approving a repository with samples sets status `completed`; approving one
  without samples sets `rejected`;
- rejecting sets `rejected` and removes the repository from dataset eligibility;
- `pending` returns it to `licence_review` (or `pending` if no samples);
- the action is refused while import is actively cloning/inspecting/processing;
- an event is logged.

## 5. Stored provenance per repository

| Field | Meaning |
| --- | --- |
| `url` | Validated source URL (local fixtures use `file://`). |
| `commit_hash`, `commit_date`, `default_branch` | Exact source snapshot. |
| `license_name`, `license_spdx` | Detected name/identifier. |
| `license_status` | `pending`, `approved`, `rejected`. |
| `license_path`, `license_sha256` | Licence file path inside the repo and hash of its bytes. |
| `license_source` | `file:<name>`, `manifest`, or `none`. |
| `license_review_note`, `license_reviewed_at`, `license_auto` | Owner decision evidence. |
| `processed_at` | When file-level processing finished. |

Each inspected file also records language, category, decision, reason, size,
SHA-256, line count, chunk count, and token estimate. Each sample embeds source
URL, commit, path, line range, licence, and category metadata.

## 6. Dataset-level licence manifest

Dataset builds create a Phase 4 `DatasetManifest` with:

- one `LicenseRecord` per distinct licence key, with rights status
  (`permissive` for allowlisted licences, `owner-reviewed` otherwise), review
  status `approved`, and copyleft/conditional restrictions where applicable;
- one `SourceRecord` per included repository, containing source name, locator,
  commit/version, acquisition timestamp, licence record ID, content hash,
  included sample count, languages, preprocessing version, privacy review
  status (`approved`), inclusion reason, owner approval reference, and status.

`manifest.validate(require_approved=True)` and
`manifest.verify_sources(workspace_dir)` run before the dataset is accepted.
The manifest is stored as `manifest.json`; a readable copy is stored as
`license_manifest.json` and mirrored into the dataset's `license_manifest`
database column and statistics. Dataset records expose per-sample source URL,
licence, and repository ID through `GET /api/datasets/{id}/records`.

## 7. Attribution and preservation

- The licence text is preserved byte-for-byte in the workspace copy.
- Source URLs, commit hashes, file paths, and licence identifiers follow every
  chunk into the dataset and into checkpoints' dataset metadata.
- Excluding a repository prevents future builds but does not rewrite older
  immutable datasets.
- Deleting or altering source files after import is outside the Studio's
  behaviour; reprocessing re-reads the validated shallow clone.

## 8. Limitations

- Detection is text/heuristic based; unusual custom licences are not
  auto-classified.
- Multiple licences in one repository (e.g. per-directory) are not resolved
  file-by-file; the top-level licence governs the recorded decision.
- Manifest-only declarations are not treated as approval.
- The Studio does not fetch licence metadata from a remote API.
- Licence approval is a recorded owner judgement; it is not legal advice.
