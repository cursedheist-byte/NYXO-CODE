"""Acquire permissively licensed Python source repositories for corpus v4.

For every repository the script records the pinned commit, the license reported
by GitHub, the license file text hash and the extracted byte count. Only
allow-listed SPDX licenses are accepted. Tarballs are deleted after extraction;
only *.py plus license/notice files are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGING = ROOT / "studio/workspace/external/sources"
ALLOWED = {
    "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "PSF-2.0",
    "ISC", "MPL-2.0",
}
REPOS = [
    "python/cpython",
    "django/django",
    "pandas-dev/pandas",
    "numpy/numpy",
    "pytest-dev/pytest",
    "psf/requests",
    "pallets/flask",
    "scikit-learn/scikit-learn",
    "encode/httpx",
    "psf/black",
    "sqlalchemy/sqlalchemy",
    "pydantic/pydantic",
]
MAX_FILE_BYTES = 1_500_000
MAX_REPO_BYTES = 60_000_000


def get_json(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "NYXO-CODE-dataset-audit"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def download(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "NYXO-CODE-dataset-audit"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def safe_extract(data: bytes, destination: Path) -> dict:
    extracted = 0
    files = 0
    licenses: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        members = archive.getmembers()
        for member in members:
            if not member.isfile():
                continue
            name = member.name
            if name.startswith("/") or ".." in Path(name).parts:
                continue
            parts = Path(name).parts
            # Drop the leading "<repo>-<sha>/" component.
            relative = Path(*parts[1:]) if len(parts) > 1 else Path(parts[0])
            lowered = relative.name.lower()
            if lowered.endswith((".py",)) and member.size <= MAX_FILE_BYTES:
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                payload = handle.read()
                target.write_bytes(payload)
                extracted += len(payload)
                files += 1
            elif lowered.startswith(("license", "licence", "copying", "notice")):
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                text = handle.read().decode("utf-8", "replace")
                lic_dir = destination / "LICENSES"
                lic_dir.mkdir(parents=True, exist_ok=True)
                target = lic_dir / relative.name
                target.write_bytes(text.encode("utf-8"))
                licenses.append(
                    {
                        "path": str(target.relative_to(destination)),
                        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                        "bytes": len(text.encode("utf-8")),
                    }
                )
            if extracted >= MAX_REPO_BYTES:
                break
    return {"files": files, "bytes": extracted, "license_files": licenses}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--staging", type=Path, default=STAGING)
    parser.add_argument("--repo", action="append", default=None)
    parser.add_argument(
        "--override",
        action="append",
        default=[],
        help="repo=SPDX for repos whose LICENSE file is verified manually while GitHub reports NOASSERTION",
    )
    args = parser.parse_args()
    overrides = dict(item.split("=", 1) for item in args.override)
    repos = args.repo or REPOS
    args.staging.mkdir(parents=True, exist_ok=True)
    records = []
    for repo in repos:
        started = time.time()
        meta = get_json(f"https://api.github.com/repos/{repo}")
        license_info = meta.get("license") or {}
        spdx = license_info.get("spdx_id")
        override_spdx = overrides.get(repo)
        if spdx not in ALLOWED and override_spdx in ALLOWED:
            spdx = override_spdx
        if spdx not in ALLOWED:
            print(json.dumps({"event": "skipped_license", "repo": repo, "license": spdx}), flush=True)
            continue
        commit = get_json(f"https://api.github.com/repos/{repo}/commits/{meta['default_branch']}")["sha"]
        tarball = download(f"https://codeload.github.com/{repo}/tar.gz/{commit}")
        slug = repo.replace("/", "__")
        destination = args.staging / slug
        if destination.exists():
            shutil.rmtree(destination)
        destination.mkdir(parents=True)
        stats = safe_extract(tarball, destination)
        record = {
            "repo": repo,
            "url": meta["html_url"],
            "commit": commit,
            "license_spdx": spdx,
            "license_name": license_info.get("name"),
            "license_override": repo in overrides,
            "license_verification": (
                "manual review of LICENSE text" if repo in overrides
                else "GitHub license detector"
            ),
            "default_branch": meta["default_branch"],
            "tarball_bytes": len(tarball),
            "extracted_py_files": stats["files"],
            "extracted_py_bytes": stats["bytes"],
            "license_files": stats["license_files"],
            "downloaded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (destination / "provenance.json").write_text(
            json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        records.append(record)
        print(json.dumps({"event": "acquired", "repo": repo, "license": spdx,
                          "commit": commit[:12], "files": stats["files"],
                          "bytes": stats["bytes"], "seconds": round(time.time() - started, 1)}), flush=True)
    index_path = args.staging / "acquisition.json"
    existing: list[dict] = []
    if index_path.exists():
        existing = json.loads(index_path.read_text(encoding="utf-8"))
    merged = {record["repo"]: record for record in existing}
    merged.update({record["repo"]: record for record in records})
    index_path.write_text(
        json.dumps([merged[key] for key in sorted(merged)], indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"event": "done", "repos": len(records)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
