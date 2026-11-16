"""Submit the expanded coding-corpus build to the local Studio API.

Selects completed, licence-approved, non-excluded remote repositories (excluding
the local E2E fixtures), writes a reproducible build request, submits it, and
optionally waits for the dataset job to finish. Does not train, freeze, or
replace any tokenizer.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "studio" / "workspace" / "studio.db"
DEFAULT_BASE = "http://127.0.0.1:8000"


def _request(base: str, path: str, payload: dict[str, Any] | None = None) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urlopen(request, timeout=120) as response:
            return json.load(response)
    except HTTPError as exc:
        raise SystemExit(f"{path} failed ({exc.code}): {exc.read().decode('utf-8', 'replace')[:1200]}")


def _eligible_repositories() -> list[dict[str, Any]]:
    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row
        rows = connection.execute(
            """
            select id, name, url, commit_hash, license_spdx, samples
            from repositories
            where status = 'completed'
              and license_status = 'approved'
              and excluded = 0
              and source_kind = 'remote'
              and samples > 0
            order by name
            """
        ).fetchall()
    return [dict(row) for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--name", default="NYXO-CODE-CODING-CORPUS")
    parser.add_argument("--max-sample-tokens", type=int, default=256)
    parser.add_argument("--owner-reference", default="nyxo-owner-mission-2026-11-05-coding-corpus")
    parser.add_argument("--notes", default="Expanded licence-approved repository corpus; repository-level isolation.")
    parser.add_argument("--request-out", type=Path, default=ROOT / "configs" / "data" / "coding_corpus_request.json")
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--timeout", type=int, default=21600)
    args = parser.parse_args()

    repositories = _eligible_repositories()
    if not repositories:
        print("no eligible repositories", file=sys.stderr)
        return 2
    payload = {
        "name": args.name,
        "repository_ids": [row["id"] for row in repositories],
        "languages": [],
        "categories": [],
        "train_ratio": 0.8,
        "validation_ratio": 0.1,
        "test_ratio": 0.1,
        "seed": 1337,
        "near_duplicate_threshold": 0.9,
        "exclude_exact_duplicates": True,
        "exclude_near_duplicates": True,
        "max_sample_tokens": args.max_sample_tokens,
        "owner_approval_reference": args.owner_reference,
        "notes": args.notes,
        "prevent_source_leakage": True,
        "require_source_isolation": True,
    }
    request_record = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "request": payload,
        "repositories": repositories,
        "treat_as": "dataset-build authorization only; not a training approval and not a freeze",
    }
    args.request_out.write_text(json.dumps(request_record, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.request_out} ({len(repositories)} repositories)")

    response = _request(args.base, "/api/datasets", payload)
    dataset = response["dataset"]
    print(json.dumps({"dataset_id": dataset["id"], "label": dataset["label"], "job_id": response["job_id"]}))
    if not args.wait:
        return 0

    deadline = time.monotonic() + args.timeout
    last = ""
    while time.monotonic() < deadline:
        time.sleep(20)
        detail = _request(args.base, f"/api/datasets/{dataset['id']}")
        status = detail.get("status")
        message = f"status={status} records={detail.get('records')} tokens={detail.get('tokens')}"
        if message != last:
            print(message, flush=True)
            last = message
        if status in ("ready", "frozen", "failed", "rejected"):
            print(json.dumps({
                "status": status,
                "train": detail.get("train_count"),
                "validation": detail.get("validation_count"),
                "test": detail.get("test_count"),
                "records": detail.get("records"),
                "tokens": detail.get("tokens"),
                "error": detail.get("error"),
            }))
            return 0 if status in ("ready", "frozen") else 1
    print("timed out waiting for dataset build", file=sys.stderr)
    return 3


if __name__ == "__main__":
    raise SystemExit(main())
