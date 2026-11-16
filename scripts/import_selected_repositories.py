"""Import license-approved repositories into Studio in controlled batches.

Reads the curated selection manifest, skips URLs that already exist in Studio,
then submits at most ``--batch-size`` new repository URLs. With ``--wait`` the
script polls the batch until every repository reaches a terminal state.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SELECTION = ROOT / "configs" / "data" / "repository_selection.json"
DEFAULT_BASE = "http://127.0.0.1:8000"
TERMINAL = {"completed", "rejected", "failed", "licence_review"}


def _request(base: str, path: str, payload: dict[str, Any] | None = None) -> Any:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST" if payload is not None else "GET",
    )
    try:
        with urlopen(request, timeout=60) as response:
            return json.load(response)
    except HTTPError as exc:
        raise SystemExit(f"{path} failed ({exc.code}): {exc.read().decode('utf-8', 'replace')[:800]}")


def _normalize(url: str) -> str:
    return url.strip().rstrip("/").removesuffix(".git")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, default=DEFAULT_SELECTION)
    parser.add_argument("--base", default=DEFAULT_BASE)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    wanted = selection["new_imports"]

    register = _request(args.base, "/api/repositories?limit=500")
    existing = {_normalize(item["url"]): item for item in register["items"]}
    pending = [item for item in wanted if _normalize(item["url"]) not in existing]
    if not pending:
        print(json.dumps({"pending": 0, "message": "All selected repositories already imported"}))
        return 0

    batch = pending[: args.batch_size]
    urls = [item["url"] for item in batch]
    print("importing:", *urls, sep="\n  ")
    response = _request(args.base, "/api/repositories/import", {"urls": urls})
    print(json.dumps({"requested": response["requested"], "queued": response["queued"]}, indent=2))
    for result in response["results"]:
        if not result["ok"]:
            print("  rejected at submit:", result["url"], result["error"])

    if not args.wait:
        return 0

    ids = {result["repository"]["id"] for result in response["results"] if result["ok"]}
    deadline = time.monotonic() + args.timeout
    last_line = ""
    while time.monotonic() < deadline:
        time.sleep(10)
        current = _request(args.base, "/api/repositories?limit=500")["items"]
        rows = [item for item in current if item["id"] in ids]
        states: dict[str, int] = {}
        for item in rows:
            states[item["status"]] = states.get(item["status"], 0) + 1
        line = json.dumps(states, sort_keys=True)
        if line != last_line:
            print("batch status:", line, flush=True)
            last_line = line
        if rows and all(item["status"] in TERMINAL for item in rows):
            for item in sorted(rows, key=lambda row: row["name"]):
                print(
                    f"  {item['status']:14} {item['name']:32} samples={item.get('samples')} "
                    f"files={item.get('files_accepted')} license={item.get('license', {}).get('spdx')}"
                )
            return 0
    print("wait timed out", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
