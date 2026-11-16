"""Acquire MBPP and HumanEval from pinned official commits with license evidence.

Only the two pinned raw.githubusercontent.com URLs below are fetched. Every
artifact is hashed, license files are stored next to the data, and the manifest
records commit, license, attribution, and structural validation results.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = ROOT / "studio/workspace/external"

MBPP_COMMIT = "0eebfd403ba438bfd14cb70b9b24a7745c997083"
HUMANEVAL_COMMIT = "b9453e8f1865df0a0057a1383767caa400acfbcf"
MAX_BYTES = 8_000_000

ARTIFACTS = [
    {
        "dataset": "mbpp",
        "name": "mbpp.jsonl",
        "url": f"https://raw.githubusercontent.com/google-research/google-research/{MBPP_COMMIT}/mbpp/mbpp.jsonl",
        "commit": MBPP_COMMIT,
        "compression": None,
    },
    {
        "dataset": "mbpp",
        "name": "README.md",
        "url": f"https://raw.githubusercontent.com/google-research/google-research/{MBPP_COMMIT}/mbpp/README.md",
        "commit": MBPP_COMMIT,
        "compression": None,
    },
    {
        "dataset": "mbpp",
        "name": "LICENSE",
        "url": f"https://raw.githubusercontent.com/google-research/google-research/{MBPP_COMMIT}/LICENSE",
        "commit": MBPP_COMMIT,
        "compression": None,
    },
    {
        "dataset": "human-eval",
        "name": "HumanEval.jsonl.gz",
        "url": f"https://raw.githubusercontent.com/openai/human-eval/{HUMANEVAL_COMMIT}/data/HumanEval.jsonl.gz",
        "commit": HUMANEVAL_COMMIT,
        "compression": "gzip",
    },
    {
        "dataset": "human-eval",
        "name": "LICENSE",
        "url": f"https://raw.githubusercontent.com/openai/human-eval/{HUMANEVAL_COMMIT}/LICENSE",
        "commit": HUMANEVAL_COMMIT,
        "compression": None,
    },
    {
        "dataset": "human-eval",
        "name": "README.md",
        "url": f"https://raw.githubusercontent.com/openai/human-eval/{HUMANEVAL_COMMIT}/README.md",
        "commit": HUMANEVAL_COMMIT,
        "compression": None,
    },
]

LICENSES = {
    "mbpp": {
        "spdx": "CC-BY-4.0",
        "evidence": [
            "https://huggingface.co/api/datasets/google-research-datasets/mbpp (cardData.license = cc-by-4.0)",
            f"https://raw.githubusercontent.com/google-research/google-research/{MBPP_COMMIT}/LICENSE (Apache-2.0 repository license)",
        ],
        "attribution": "Mostly Basic Python Problems (MBPP), Austin et al., 2021, Google Research.",
    },
    "human-eval": {
        "spdx": "MIT",
        "evidence": [
            f"https://raw.githubusercontent.com/openai/human-eval/{HUMANEVAL_COMMIT}/LICENSE",
        ],
        "attribution": "OpenAI HumanEval, Chen et al., 2021.",
    },
}


def fetch(url: str) -> bytes:
    if not url.startswith("https://raw.githubusercontent.com/"):
        raise ValueError(f"Refusing non-allowlisted URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "NYXO-CODE-dataset-audit"})
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read(MAX_BYTES + 1)
    if len(payload) > MAX_BYTES:
        raise ValueError(f"Artifact exceeds {MAX_BYTES} bytes: {url}")
    return payload


def validate(dataset: str, payload: bytes) -> dict:
    if dataset == "mbpp":
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line.strip()]
        required = {"text", "code", "task_id", "test_setup_code", "test_list"}
        missing = [i for i, row in enumerate(rows) if not required.issubset(row)]
        if missing or len(rows) != 974:
            raise ValueError(f"MBPP validation failed: rows={len(rows)} missing={missing[:5]}")
        return {"format": "jsonl", "rows": len(rows), "fields": sorted(required)}
    if dataset == "human-eval":
        with gzip.GzipFile(fileobj=io.BytesIO(payload)) as handle:
            text = handle.read().decode("utf-8")
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        required = {"task_id", "prompt", "canonical_solution", "test", "entry_point"}
        missing = [i for i, row in enumerate(rows) if not required.issubset(row)]
        if missing or len(rows) != 164:
            raise ValueError(f"HumanEval validation failed: rows={len(rows)} missing={missing[:5]}")
        return {"format": "jsonl.gz", "rows": len(rows), "fields": sorted(required)}
    return {}


def main() -> int:
    records = []
    for artifact in ARTIFACTS:
        target_dir = EXTERNAL / artifact["dataset"]
        target_dir.mkdir(parents=True, exist_ok=True)
        payload = fetch(artifact["url"])
        target = target_dir / artifact["name"]
        target.write_bytes(payload)
        record = {
            "dataset": artifact["dataset"],
            "name": artifact["name"],
            "url": artifact["url"],
            "commit": artifact["commit"],
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "license_spdx": LICENSES[artifact["dataset"]]["spdx"],
        }
        records.append(record)
        print(json.dumps({"event": "downloaded", **record}), flush=True)

    by_dataset: dict[str, list[dict]] = {}
    for record in records:
        by_dataset.setdefault(record["dataset"], []).append(record)
    summary = {}
    for dataset, items in by_dataset.items():
        data = next(item for item in items if item["name"].startswith(("mbpp.", "HumanEval.")))
        raw = (EXTERNAL / dataset / data["name"]).read_bytes()
        summary[dataset] = validate(dataset, raw)

    manifest = {
        "schema_version": 1,
        "acquired_at": datetime.now(timezone.utc).isoformat(),
        "purpose": "Execution-verified short Python task pairs and a functional development set for NYXO-CODE Python specialization",
        "datasets": {
            dataset: {
                "commit": items[0]["commit"],
                "license_spdx": LICENSES[dataset]["spdx"],
                "license_evidence": LICENSES[dataset]["evidence"],
                "attribution": LICENSES[dataset]["attribution"],
                "artifacts": items,
                "validation": summary[dataset],
            }
            for dataset, items in sorted(by_dataset.items())
        },
        "usage": {
            "mbpp": {"train_task_ids": "601-974", "dev_task_ids": "511-600", "test_task_ids": "11-510", "prompt_task_ids": "1-10"},
            "human-eval": {"dev": "all 164 tasks; never trained on"},
        },
        "host_execution": False,
        "note": "Canonical solutions will be executed only inside the WSL2 sandbox during verification.",
    }
    path = EXTERNAL / "verified_tasks_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "manifest", "path": str(path), **summary}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
