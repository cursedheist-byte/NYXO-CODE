"""Screen candidate repositories by inspecting their actual root license text.

The script never clones a repository. It asks Git for the default-branch commit,
fetches the license files at that exact commit from raw.githubusercontent.com,
hashes them, applies the Studio allowlist, and writes a reproducible register.

Only approved results are eligible for the Studio import step. A missing,
unrecognized, copyleft, or conditional license is never auto-approved.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "studio" / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from app.services.license_service import AUTO_APPROVED_SPDX, _detect_from_text  # noqa: E402

LICENSE_CANDIDATES = (
    "LICENSE",
    "LICENSE.md",
    "LICENSE.txt",
    "LICENSE.rst",
    "license",
    "license.md",
    "license.txt",
    "license.rst",
    "LICENCE",
    "LICENCE.md",
    "LICENCE.txt",
    "licence",
    "licence.md",
    "licence.txt",
    "COPYING",
    "COPYING.md",
    "COPYING.txt",
    "copying",
    "copying.md",
    "copying.txt",
    "LICENSE-MIT",
    "LICENSE-APACHE",
    "LICENSE.MIT",
    "LICENSE.APACHE",
    "license-mit",
    "license-apache",
    "license.mit",
    "license.apache",
    "UNLICENSE",
    "unlicense",
    "COPYRIGHT",
    "copyright",
    "NOTICE",
)
USER_AGENT = "NYXO-CODE-license-screen/1.0"
COPYLEFT = {
    "GPL-2.0",
    "GPL-3.0",
    "AGPL-3.0",
    "LGPL-2.1",
    "LGPL-3.0",
    "MPL-2.0",
    "EPL-2.0",
    "SSPL-1.0",
}


def _normalize_repo(url: str) -> str:
    value = url.strip().rstrip("/")
    if value.endswith(".git"):
        value = value[:-4]
    return value


def _owner_repo(url: str) -> tuple[str, str]:
    parts = url.split("github.com/", 1)
    if len(parts) != 2:
        raise ValueError(f"Not a GitHub repository URL: {url}")
    owner, repo = parts[1].split("/", 1)
    return owner, repo


def _kill_tree(process: subprocess.Popen[Any]) -> None:
    if os.name == "nt":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(process.pid)],
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=20,
        )
    else:
        process.kill()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def _run_ls_remote(url: str) -> tuple[str | None, str | None, str | None]:
    # Redirect to temp files instead of pipes: helper processes spawned by Git can
    # inherit pipe handles on Windows and keep communicate() blocked past timeout.
    with tempfile.TemporaryFile() as stdout_file, tempfile.TemporaryFile() as stderr_file:
        try:
            process = subprocess.Popen(
                ["git", "ls-remote", "--symref", url, "HEAD"],
                stdout=stdout_file,
                stderr=stderr_file,
                stdin=subprocess.DEVNULL,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GIT_ASKPASS": "echo"},
            )
        except OSError as exc:
            return None, None, f"ls-remote failed: {type(exc).__name__}: {exc}"
        deadline = time.monotonic() + 90
        while process.poll() is None:
            if time.monotonic() >= deadline:
                _kill_tree(process)
                return None, None, "ls-remote timed out after 90s"
            time.sleep(0.1)
        stdout_file.seek(0)
        stderr_file.seek(0)
        stdout = stdout_file.read().decode("utf-8", errors="replace")
        stderr = stderr_file.read().decode("utf-8", errors="replace")
    if process.returncode != 0:
        return None, None, f"ls-remote exited {process.returncode}: {stderr.strip()[:500]}"
    branch: str | None = None
    commit: str | None = None
    for line in stdout.splitlines():
        if line.startswith("ref:") and line.endswith("HEAD"):
            branch = line.split("ref:", 1)[1].split("HEAD", 1)[0].strip()
            if branch.startswith("refs/heads/"):
                branch = branch[len("refs/heads/") :]
        elif line.endswith("HEAD"):
            commit = line.split("\t", 1)[0].strip() or None
    if not commit:
        return branch, None, "ls-remote did not return a HEAD commit"
    return branch, commit, None


def _fetch(url: str) -> bytes | None:
    curl = shutil.which("curl")
    if curl:
        try:
            completed = subprocess.run(
                [
                    curl,
                    "--silent",
                    "--show-error",
                    "--location",
                    "--fail",
                    "--max-time",
                    "25",
                    "--connect-timeout",
                    "10",
                    "--user-agent",
                    USER_AGENT,
                    url,
                ],
                capture_output=True,
                timeout=40,
                stdin=subprocess.DEVNULL,
                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
            )
        except subprocess.TimeoutExpired:
            return None
        if completed.returncode == 0:
            return completed.stdout
        if completed.returncode in {22, 28, 37, 47}:  # HTTP error, timeout, missing, redirects
            return None
        raise RuntimeError(
            f"curl failed for {url} (exit {completed.returncode}): "
            f"{completed.stderr.decode('utf-8', errors='replace')[:300]}"
        )

    last_error: Exception | None = None
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": USER_AGENT})
            with urlopen(request, timeout=45) as response:
                return response.read()
        except HTTPError as exc:
            if exc.code == 404:
                return None
            last_error = exc
        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"fetch failed for {url}: {last_error}")


def _classify(spdx: str | None) -> tuple[str, str]:
    if not spdx:
        return "pending", "No recognized permissive license text; manual review required."
    parts = [part.strip() for part in spdx.split(" OR ")]
    if all(part in AUTO_APPROVED_SPDX for part in parts):
        return "approved", f"All license options are on the permissive allowlist: {spdx}."
    if any(part in COPYLEFT for part in parts):
        return "excluded", f"Copyleft or conditional license ({spdx}); not auto-approved."
    return "pending", f"License {spdx} is not on the permissive allowlist."


def screen(candidate: dict[str, Any], evidence_root: Path) -> dict[str, Any]:
    url = _normalize_repo(candidate["url"])
    origin = candidate.get("origin", "discovered")
    result: dict[str, Any] = {
        "url": url,
        "origin": origin,
        "category": candidate.get("category"),
        "rationale": candidate.get("rationale"),
        "screened_at": datetime.now(timezone.utc).isoformat(),
        "branch": None,
        "commit": None,
        "license_files": [],
        "spdx": None,
        "status": "pending",
        "note": "",
        "evidence_dir": None,
        "error": None,
    }
    try:
        owner, repo = _owner_repo(url)
    except ValueError as exc:
        result["error"] = str(exc)
        return result
    branch, commit, error = _run_ls_remote(url)
    result["branch"] = branch
    result["commit"] = commit
    if error or not commit:
        result["error"] = error
        return result

    safe = f"{owner}__{repo}".replace("/", "_")
    evidence_dir = evidence_root / safe
    evidence_dir.mkdir(parents=True, exist_ok=True)
    result["evidence_dir"] = str(evidence_dir.relative_to(ROOT)).replace("\\", "/")

    def _probe(name: str) -> tuple[str, bytes | None, str | None]:
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{commit}/{name}"
        try:
            return name, _fetch(raw_url), raw_url
        except RuntimeError as exc:
            return name, None, f"{exc}"

    with ThreadPoolExecutor(max_workers=12) as pool:
        probed = list(pool.map(_probe, LICENSE_CANDIDATES))

    documents: list[tuple[str, bytes]] = []
    for name, payload, raw_url in probed:
        if payload is None or not payload.strip():
            continue
        path = evidence_dir / name
        path.write_bytes(payload)
        documents.append((name, payload))
        result["license_files"].append(
            {
                "path": name,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
                "url": raw_url,
            }
        )

    if not documents:
        result["status"] = "pending"
        result["note"] = "No root LICENSE/COPYING/LICENCE file found at the pinned commit."
        return result

    primary_name, primary = documents[0]
    spdx, detected_note = _detect_from_text(primary.decode("utf-8", errors="replace"))
    # Dual-license repos often ship a short COPYING notice plus separate texts;
    # prefer the first document whose full text is recognizable.
    for name, payload in documents:
        candidate_spdx, candidate_note = _detect_from_text(payload.decode("utf-8", errors="replace"))
        if candidate_spdx:
            primary_name, primary, spdx, detected_note = name, payload, candidate_spdx, candidate_note
            break
    result["spdx"] = spdx
    result["primary_file"] = primary_name
    status, status_note = _classify(spdx)
    lowered = "\n".join(
        payload.decode("utf-8", errors="replace").lower() for _, payload in documents
    )
    mixed_markers = (
        "python software foundation license",
        "psf license",
        "licensed under different licenses",
    )
    if status == "approved" and any(marker in lowered for marker in mixed_markers):
        status = "pending"
        status_note = (
            f"Primary license is {spdx}, but the file records mixed or differently licensed "
            "portions; owner review is required."
        )
    names = [name for name, _ in documents]
    dual = "LICENSE-MIT" in names and "LICENSE-APACHE" in names
    result["status"] = status
    result["note"] = " ".join(
        part
        for part in (
            detected_note + ".",
            status_note,
            "Dual-license files LICENSE-MIT and LICENSE-APACHE were both retained."
            if dual
            else "",
            "NOTICE retained for third-party attribution review."
            if "NOTICE" in names
            else "",
        )
        if part
    )
    return result


def _search_pool(payload: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for item in payload.get("named", []):
        candidates.append({**item, "origin": "owner_named"})
    for item in payload.get("discovered", []):
        candidates.append({**item, "origin": "discovered"})
    return candidates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates",
        type=Path,
        default=ROOT / "configs" / "data" / "repository_candidates.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "studio" / "workspace" / "license_screen",
    )
    parser.add_argument("--limit", type=int, default=0, help="Screen at most N candidates")
    parser.add_argument("--resume", action="store_true", help="Reuse completed results")
    parser.add_argument(
        "--retry-nonapproved",
        action="store_true",
        help="Re-screen cached pending/excluded results with the current detector",
    )
    args = parser.parse_args()

    all_candidates = _search_pool(json.loads(args.candidates.read_text(encoding="utf-8")))
    candidates = all_candidates[: args.limit] if args.limit else all_candidates
    args.output.mkdir(parents=True, exist_ok=True)
    register_path = args.output / "screening.json"
    existing: dict[str, dict[str, Any]] = {}
    if args.resume and register_path.is_file():
        previous = json.loads(register_path.read_text(encoding="utf-8"))
        existing = {item["url"]: item for item in previous.get("results", [])}

    # Writing back the full merged register keeps chunked --limit runs lossless.
    merged: dict[str, dict[str, Any]] = dict(existing)
    order: list[str] = []
    for candidate in all_candidates:
        url = _normalize_repo(candidate["url"])
        if url not in order:
            order.append(url)

    def write_register() -> None:
        ordered = [merged[url] for url in order if url in merged]
        ordered.extend(item for url, item in merged.items() if url not in order)
        register_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "policy": "Only permissive allowlisted SPDX licenses are auto-approved; everything else is excluded or pending owner review.",
                    "allowlist": sorted(AUTO_APPROVED_SPDX),
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    "results": ordered,
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

    seen: set[str] = set()
    for index, candidate in enumerate(candidates, start=1):
        url = _normalize_repo(candidate["url"])
        if url in seen:
            continue
        seen.add(url)
        if url in existing:
            cached = existing[url]
            reuse = cached.get("status") == "approved" or (
                not args.retry_nonapproved and cached.get("status") in {"approved", "excluded"}
            )
            if reuse:
                print(f"[{index}/{len(candidates)}] cached {url} -> {cached['status']}", flush=True)
                continue
        print(f"[{index}/{len(candidates)}] screening {url}", flush=True)
        started = time.monotonic()
        result = screen(candidate, args.output)
        merged[url] = result
        print(
            f"    {result['status']}: {result['spdx']} ({result.get('primary_file') or 'none'})"
            f" in {time.monotonic() - started:.1f}s"
            + (f" ERROR={result['error']}" if result.get("error") else ""),
            flush=True,
        )
        write_register()

    counts: dict[str, int] = {}
    for item in merged.values():
        counts[item["status"]] = counts.get(item["status"], 0) + 1
    print(json.dumps({"total": len(merged), "status_counts": counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
