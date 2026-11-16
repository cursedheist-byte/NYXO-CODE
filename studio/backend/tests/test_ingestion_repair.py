"""Ingestion engine repair tests: jobs, Git, discovery, recovery, and settings.

All repositories are local Git fixtures. No test requires internet access.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from conftest import MIT_LICENSE, make_repository, wait_for, wait_for_job

from app.config import get_settings
from app.db import SessionLocal
from app.models import Job, Repository, utcnow
from app.services.git_service import (
    GitCommandError,
    clone_repository,
    list_tracked_files,
    verify_clone,
)
from app.services.ingestion import recover_interrupted_imports
from app.services.jobs import get_runner
from app.services.repo_intelligence import extract_repository_content
from app.services.security import ValidatedSource


def _python_module(index: int, body_lines: int = 10) -> str:
    lines = [f'"""Generated module {index} used by the ingestion repair suite."""\n\n']
    for function_index in range(body_lines):
        lines.extend(
            [
                f"def task_{index}_{function_index}(value: int) -> int:\n",
                f'    """Helper {index}-{function_index}."""\n',
                f"    return value * {function_index + 1} + {index}\n\n",
            ]
        )
    return "".join(lines)


@pytest.fixture(scope="module")
def repair_repositories(client):
    settings = get_settings()
    root = settings.local_import_root
    assert root is not None
    root.mkdir(parents=True, exist_ok=True)

    small = make_repository(
        root,
        "repair_small",
        {
            "LICENSE": MIT_LICENSE,
            "README.md": "# Repair small\n\nTiny fixture repository for the repair suite.\n",
            "src/core.py": _python_module(0, 4),
        },
    )
    mit = make_repository(
        root,
        "repair_mit",
        {
            "LICENSE": MIT_LICENSE,
            "src/mit.py": _python_module(1, 4),
        },
    )
    large = make_repository(
        root,
        "repair_large",
        {
            "LICENSE": MIT_LICENSE,
            **{f"pkg/module_{index}.py": _python_module(index, 6) for index in range(150)},
        },
    )
    no_license = make_repository(
        root,
        "repair_no_license",
        {"src/plain.py": _python_module(2, 4)},
    )
    capped = make_repository(
        root,
        "repair_capped",
        {
            "LICENSE": MIT_LICENSE,
            **{f"src/file_{index}.py": _python_module(index, 3) for index in range(30)},
        },
    )
    big_file = make_repository(
        root,
        "repair_big_file",
        {
            "LICENSE": MIT_LICENSE,
            "src/huge.py": (
                '"""Deliberately large module."""\n\n'
                + "\n".join(f"VALUE_{index} = {index}" for index in range(60000))
                + "\n"
            ),
        },
    )
    e2e_a = make_repository(
        root,
        "repair_e2e_a",
        {"LICENSE": MIT_LICENSE, "a.py": _python_module(3, 3)},
    )
    e2e_b = make_repository(
        root,
        "repair_e2e_b",
        {"LICENSE": MIT_LICENSE, "b.py": _python_module(4, 3)},
    )
    restart = make_repository(
        root,
        "repair_restart",
        {"LICENSE": MIT_LICENSE, "restart.py": _python_module(5, 4)},
    )
    incomplete = make_repository(
        root,
        "repair_incomplete",
        {"LICENSE": MIT_LICENSE, "fresh.py": _python_module(6, 4)},
    )
    stale = make_repository(
        root,
        "repair_stale",
        {"LICENSE": MIT_LICENSE, "stale.py": _python_module(7, 4)},
    )
    duplicate = make_repository(
        root,
        "repair_duplicate",
        {"LICENSE": MIT_LICENSE, "dup.py": _python_module(9, 3)},
    )
    e2e_counts = make_repository(
        root,
        "repair_e2e_counts",
        {
            "LICENSE": MIT_LICENSE,
            "billing.py": _python_module(8, 5),
            "notes.md": "# Counts\n\nEnd-to-end count parity fixture.\n",
            "assets/logo.png": b"\x89PNG\r\n\x1a\n\x00binary",
        },
    )
    empty = root / "repair_empty"
    empty.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "--quiet"],
        cwd=str(empty),
        check=True,
        capture_output=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )
    not_a_repo = root / "repair_not_a_repo"
    not_a_repo.mkdir(parents=True, exist_ok=True)

    return {
        "small": small,
        "mit": mit,
        "large": large,
        "no_license": no_license,
        "capped": capped,
        "big_file": big_file,
        "e2e_a": e2e_a,
        "e2e_b": e2e_b,
        "restart": restart,
        "incomplete": incomplete,
        "stale": stale,
        "e2e_counts": e2e_counts,
        "duplicate": duplicate,
        "empty": empty,
        "not_a_repo": not_a_repo,
    }


def _import(client, path: Path) -> dict:
    response = client.post("/api/repositories/import", json={"url": str(path)})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["queued"] == 1, body
    return body["results"][0]["repository"]


def _wait_repository(client, repository_id: str, timeout: float = 240.0) -> dict:
    def settled() -> bool:
        repository = client.get(f"/api/repositories/{repository_id}").json()
        return repository["status"] in {"completed", "rejected", "licence_review", "failed"}

    wait_for(settled, timeout=timeout, message=f"repository {repository_id}")
    return client.get(f"/api/repositories/{repository_id}").json()


def _set_limits(client, **changes) -> dict:
    current = client.get("/api/settings").json()["limits"]
    merged = {**current, **changes}
    response = client.put("/api/settings", json={"limits": merged})
    assert response.status_code == 200, response.text
    return current


def _restore_limits(client, limits: dict) -> None:
    response = client.put("/api/settings", json={"limits": limits})
    assert response.status_code == 200, response.text


def _extract(repository: Path, settings, sample_path: Path, progress=None):
    tracked = list_tracked_files(repository)
    return extract_repository_content(
        repository_path=repository,
        repository_id="0" * 32,
        repository_url=f"file://{repository.as_posix()}",
        commit_hash="test",
        license_spdx="MIT",
        license_name="MIT",
        settings=settings,
        tracked_files=tracked,
        sample_path=sample_path,
        progress=progress,
        max_storage_bytes=256 * 1024 * 1024,
    )


def test_small_repository_completes(client, repair_repositories):
    repository = _import(client, repair_repositories["small"])
    detail = _wait_repository(client, repository["id"])
    assert detail["status"] == "completed", detail
    assert detail["stage"] is None
    assert detail["files_accepted"] >= 2
    assert detail["files_total"] >= detail["files_accepted"]
    assert detail["samples"] > 0
    assert detail["error"] is None
    job = client.get(f"/api/jobs/{repository['import_job_id']}").json()
    assert job["status"] == "completed"
    assert job["stage"] in {None, "finalizing", "completed"}
    assert job["last_activity_at"]


def test_large_repository_processes_incrementally(client, repair_repositories):
    repository = _import(client, repair_repositories["large"])
    stages: set[str] = set()
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        detail = client.get(f"/api/repositories/{repository['id']}").json()
        if detail["stage"]:
            stages.add(detail["stage"])
        if detail["status"] in {"completed", "failed", "rejected"}:
            break
        time.sleep(0.1)
    detail = _wait_repository(client, repository["id"])
    assert detail["status"] == "completed", detail
    assert detail["files_total"] >= 150
    assert detail["files_accepted"] >= 150
    assert "scanning" in stages
    result = client.get(f"/api/jobs/{repository['import_job_id']}").json()["result"]
    assert result["files_skipped_by_limit"] == 0


def test_invalid_url_is_rejected(client):
    for url in ("ftp://example.com/repo", "https://user:pass@example.com/repo", "https://127.0.0.1/repo"):
        response = client.post("/api/repositories/import", json={"url": url})
        assert response.status_code == 400, (url, response.text)
    listed = client.get("/api/repositories", params={"search": "example.com"}).json()
    assert all("example.com" not in item["url"] for item in listed["items"])


def test_git_timeout_is_reported_and_transient(monkeypatch):
    import app.services.git_service as git_service

    class StuckProcess:
        pid = 424242
        returncode = None

        def poll(self):
            return None

    monkeypatch.setattr(git_service.subprocess, "Popen", lambda *args, **kwargs: StuckProcess())
    monkeypatch.setattr(git_service, "_terminate", lambda process: None)
    with pytest.raises(GitCommandError) as caught:
        git_service.run_git(["clone", "https://example.invalid/repo"], timeout=1)
    assert caught.value.timed_out is True
    assert caught.value.transient is True
    assert "timed out" in str(caught.value)


def test_git_clone_failure_reports_exit_code(tmp_path, repair_repositories):
    source_path = repair_repositories["not_a_repo"]
    source = ValidatedSource(
        url=f"file://{source_path.as_posix()}",
        name="not_a_repo",
        kind="local_fixture",
        local_path=source_path,
    )
    destination = tmp_path / "clone"
    with pytest.raises(GitCommandError) as caught:
        clone_repository(source, destination, timeout=30)
    assert caught.value.exit_code not in (None, 0)
    assert caught.value.stderr
    assert not verify_clone(destination).valid


def test_empty_repository_is_rejected(client, repair_repositories):
    repository = _import(client, repair_repositories["empty"])
    detail = _wait_repository(client, repository["id"])
    assert detail["status"] == "rejected", detail
    assert "empty" in (detail["error"] or "").lower()
    assert detail["notes"]


def test_missing_licence_requires_owner_review(client, repair_repositories):
    repository = _import(client, repair_repositories["no_license"])
    detail = _wait_repository(client, repository["id"])
    assert detail["status"] == "licence_review", detail
    assert detail["license"]["status"] == "pending"
    assert detail["license"]["auto"] is False
    assert detail["license"]["spdx"] is None
    assert detail["samples"] > 0


def test_recognised_permissive_licence_is_auto_approved(client, repair_repositories):
    repository = _import(client, repair_repositories["mit"])
    detail = _wait_repository(client, repository["id"])
    assert detail["status"] == "completed", detail
    assert detail["license"]["status"] == "approved"
    assert detail["license"]["spdx"] == "MIT"
    assert detail["license"]["auto"] is True


def test_oversized_file_is_rejected_individually(tmp_path, repair_repositories):
    settings = get_settings()
    tight = replace(settings, limits=replace(settings.limits, max_file_kb=1))
    summary, outcomes = _extract(
        repair_repositories["big_file"],
        tight,
        tmp_path / "oversized.jsonl",
    )
    by_reason = {outcome.reason for outcome in outcomes}
    assert "too_large" in by_reason
    assert summary.files_accepted >= 1
    assert summary.files_rejected >= 1


def test_excessive_file_count_is_capped_with_note(client, repair_repositories):
    original = _set_limits(client, max_files_per_repository=5)
    try:
        repository = _import(client, repair_repositories["capped"])
        detail = _wait_repository(client, repository["id"])
        assert detail["status"] == "completed", detail
        assert detail["files_total"] == 31
        assert detail["files_accepted"] == 5
        assert detail["notes"] and "limit" in detail["notes"].lower()
        result = client.get(f"/api/jobs/{repository['import_job_id']}").json()["result"]
        assert result["files_skipped_by_limit"] == 26
        assert "26 eligible files were not inspected" in result["notes"]
    finally:
        _restore_limits(client, original)


def test_worker_exception_marks_job_failed(client):
    def explode(context):
        raise RuntimeError("deliberate worker failure")

    job_id = get_runner().submit("repair_exception", {}, explode)
    wait_for(
        lambda: client.get(f"/api/jobs/{job_id}").json()["status"] == "failed",
        timeout=30,
        message="failing job",
    )
    job = client.get(f"/api/jobs/{job_id}").json()
    assert "deliberate worker failure" in (job["error"] or "")
    assert job["finished_at"]


def test_cancellation_stops_a_running_job(client):
    runner = get_runner()
    release = threading.Event()

    def loop(context):
        while not release.is_set():
            context.check_cancelled()
            context.heartbeat("working")
            time.sleep(0.05)
        return {}

    job_id = runner.submit("repair_cancel", {}, loop)
    wait_for(
        lambda: client.get(f"/api/jobs/{job_id}").json()["status"] == "running",
        timeout=20,
        message="running cancellable job",
    )
    try:
        assert runner.cancel(job_id) is True
        wait_for(
            lambda: client.get(f"/api/jobs/{job_id}").json()["status"] == "cancelled",
            timeout=30,
            message="cancelled job",
        )
    finally:
        release.set()


def test_stale_processing_job_is_failed_by_watchdog(client, repair_repositories):
    repository_id = "1" * 32
    job_id = "2" * 32
    stale_time = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    with SessionLocal() as session:
        session.add(
            Repository(
                id=repository_id,
                url=f"file://{repair_repositories['stale'].as_posix()}",
                name="repair_stale",
                source_kind="local_fixture",
                status="processing",
                stage="processing",
                languages={},
                license_status="approved",
                last_activity_at=stale_time,
            )
        )
        session.add(
            Job(
                id=job_id,
                kind="import_repository",
                status="running",
                stage="processing",
                params={"repository_id": repository_id},
                message="Working",
                created_at=stale_time,
                started_at=stale_time,
                last_activity_at=stale_time,
            )
        )
        session.commit()

    expired = get_runner()._enforce_timeouts()
    assert job_id in expired
    job = client.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "failed"
    assert "Stalled" in (job["error"] or "")
    detail = client.get(f"/api/repositories/{repository_id}").json()
    assert detail["status"] == "failed"
    assert detail["stage"] == "processing"


def test_retry_after_policy_failure_completes(client, repair_repositories):
    original = _set_limits(client, max_repository_mb=1)
    try:
        repository = _import(client, repair_repositories["big_file"])
        detail = _wait_repository(client, repository["id"])
        assert detail["status"] == "rejected", detail
        assert "above the configured 1 MB limit" in (detail["error"] or "")
    finally:
        _restore_limits(client, original)
    retry = client.post(f"/api/repositories/{repository['id']}/retry")
    assert retry.status_code == 200, retry.text
    detail = _wait_repository(client, repository["id"])
    assert detail["status"] == "completed", detail
    assert detail["samples"] > 0


def test_duplicate_submission_is_deduplicated(client, repair_repositories):
    existing = _wait_repository(client, _import(client, repair_repositories["duplicate"])["id"])
    assert existing["status"] == "completed"
    duplicate = client.post("/api/repositories/import", json={"url": str(repair_repositories["duplicate"])})
    assert duplicate.status_code == 400
    assert "already been added" in duplicate.json()["detail"]

    runner = get_runner()
    release = threading.Event()

    def wait_job(context):
        release.wait(10)
        return {}

    params = {"repository_id": "3" * 32}
    first = runner.submit("repair_dedupe", params, wait_job)
    second = runner.submit("repair_dedupe", params, wait_job)
    try:
        assert first == second
        wait_for(
            lambda: client.get(f"/api/jobs/{first}").json()["status"] == "running",
            timeout=20,
            message="deduplicated job running",
        )
    finally:
        release.set()
    wait_for(
        lambda: client.get(f"/api/jobs/{first}").json()["status"] == "completed",
        timeout=30,
        message="deduplicated job completion",
    )


def test_concurrent_imports_both_complete(client, repair_repositories):
    response = client.post(
        "/api/repositories/import",
        json={"urls": [str(repair_repositories["e2e_a"]), str(repair_repositories["e2e_b"])]},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["queued"] == 2
    ids = [item["repository"]["id"] for item in body["results"] if item["ok"]]
    for repository_id in ids:
        detail = _wait_repository(client, repository_id)
        assert detail["status"] == "completed", detail
    stats = client.get("/api/jobs/stats").json()
    assert stats["queue_length"] == 0
    assert set(stats["gates"]) == {"clone", "inspection", "processing"}
    assert all(gate["active"] == 0 for gate in stats["gates"].values())


def test_ingestion_settings_roundtrip_and_validation(client):
    original = _set_limits(
        client,
        processing_timeout_seconds=1200,
        max_concurrent_processing=3,
        auto_retry=True,
    )
    try:
        current = client.get("/api/settings").json()["limits"]
        assert current["processing_timeout_seconds"] == 1200
        assert current["max_concurrent_processing"] == 3
        assert current["auto_retry"] is True
        stored = json.loads(Path(os.environ["NYXO_STUDIO_CONFIG"]).read_text(encoding="utf-8"))
        assert stored["limits"]["processing_timeout_seconds"] == 1200
        assert stored["limits"]["auto_retry"] is True
        metadata = client.get("/api/settings/ingestion").json()
        keys = {item["key"] for item in metadata["items"]}
        assert {"max_concurrent_clones", "clone_timeout_seconds", "auto_retry"} <= keys
        assert all(item["description"] and "recommended" in item for item in metadata["items"])
        invalid = client.put("/api/settings", json={"limits": {"max_concurrent_jobs": 10000}})
        assert invalid.status_code == 400
    finally:
        _restore_limits(client, original)


def test_restart_marks_jobs_interrupted_and_requeues(client, repair_repositories):
    repository_id = "4" * 32
    job_id = "5" * 32
    with SessionLocal() as session:
        session.add(
            Repository(
                id=repository_id,
                url=f"file://{repair_repositories['restart'].as_posix()}",
                name="repair_restart",
                source_kind="local_fixture",
                status="processing",
                stage="processing",
                languages={},
                license_status="approved",
                last_activity_at=utcnow(),
            )
        )
        session.add(
            Job(
                id=job_id,
                kind="import_repository",
                status="running",
                stage="processing",
                params={"repository_id": repository_id},
                message="Working",
                created_at=utcnow(),
                started_at=utcnow(),
                last_activity_at=utcnow(),
            )
        )
        session.commit()

    runner = get_runner()
    assert runner.mark_stale_jobs() >= 1
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "interrupted"
    requeued = recover_interrupted_imports()
    assert requeued >= 1
    detail = _wait_repository(client, repository_id)
    assert detail["status"] == "completed", detail
    assert detail["import_job_id"] != job_id
    new_job = client.get(f"/api/jobs/{detail['import_job_id']}").json()
    assert new_job["status"] == "completed"


def test_incomplete_clone_is_replaced_safely(client, repair_repositories):
    repository_id = "6" * 32
    settings = get_settings()
    directory = settings.workspace_dir / "repos" / repository_id
    partial = directory / "repo"
    partial.mkdir(parents=True, exist_ok=True)
    (partial / ".git").write_text("not a real git directory", encoding="utf-8")
    (partial / "leftover.txt").write_text("incomplete clone", encoding="utf-8")
    with SessionLocal() as session:
        session.add(
            Repository(
                id=repository_id,
                url=f"file://{repair_repositories['incomplete'].as_posix()}",
                name="repair_incomplete",
                source_kind="local_fixture",
                status="processing",
                stage="cloning",
                languages={},
                license_status="approved",
                last_activity_at=utcnow(),
            )
        )
        session.commit()

    assert verify_clone(partial).valid is False
    assert recover_interrupted_imports() >= 1
    detail = _wait_repository(client, repository_id)
    assert detail["status"] == "completed", detail
    assert verify_clone(partial).valid is True
    assert not (partial / "leftover.txt").exists()


def test_end_to_end_ingestion_reports_truthful_counts(client, repair_repositories):
    repository = _import(client, repair_repositories["e2e_counts"])
    wait_for_job(client, repository["import_job_id"], timeout=240)
    detail = client.get(f"/api/repositories/{repository['id']}").json()
    job = client.get(f"/api/jobs/{repository['import_job_id']}").json()
    assert detail["status"] == "completed"
    assert detail["files_total"] == detail["files_accepted"] + detail["files_rejected"]
    assert job["result"]["files_total"] == detail["files_total"]
    assert job["result"]["files_accepted"] == detail["files_accepted"]
    assert job["result"]["samples"] == detail["samples"]
    assert detail["commit_hash"]
    assert detail["commit_hash"] in (job["result"].get("clone", {}).get("commit") or detail["commit_hash"])
