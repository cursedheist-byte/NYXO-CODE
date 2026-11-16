"""Acceptance tests for the NYXO Repository Training Studio.

Runs against a temporary workspace with local Git fixture repositories and the
real NYXO-CODE tokenizer, model, training pipeline, and checkpointing code.
"""

from __future__ import annotations

import pytest
from conftest import wait_for, wait_for_job


@pytest.fixture(scope="module")
def state():
    return {}


def _wait_repository(client, repository_id: str, timeout: float = 300.0) -> dict:
    def settled() -> bool:
        repository = client.get(f"/api/repositories/{repository_id}").json()
        return repository["status"] in {
            "completed",
            "rejected",
            "licence_review",
            "failed",
        }

    wait_for(settled, timeout=timeout, message=f"repository {repository_id}")
    return client.get(f"/api/repositories/{repository_id}").json()


def test_health(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_single_repository_import(client, fixture_repositories, state):
    alpha = str(fixture_repositories["alpha"])
    response = client.post("/api/repositories/import", json={"url": alpha})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["queued"] == 1, body
    repository = body["results"][0]["repository"]
    state["alpha_id"] = repository["id"]
    detail = _wait_repository(client, repository["id"])
    assert detail["status"] == "completed", detail
    assert detail["license"]["status"] == "approved"
    assert detail["license"]["spdx"] == "MIT"
    assert detail["samples"] > 0
    assert detail["commit_hash"]
    assert detail["languages"].get("python", 0) >= 2


def test_invalid_url_rejected(client):
    single = client.post("/api/repositories/import", json={"url": "ftp://example.com/repo"})
    assert single.status_code == 400
    embedded = client.post(
        "/api/repositories/import", json={"url": "https://user:pass@example.com/repo"}
    )
    assert embedded.status_code == 400
    bulk = client.post(
        "/api/repositories/import",
        json={"urls": ["ftp://example.com/repo", "https://user:pass@example.com/repo", ""]},
    )
    assert bulk.status_code == 200
    assert bulk.json()["queued"] == 0
    assert all(not item["ok"] for item in bulk.json()["results"])
    listed = client.get("/api/repositories").json()
    assert all(item["url"] != "ftp://example.com/repo" for item in listed["items"])


def test_multiple_repository_import(client, fixture_repositories, state):
    response = client.post(
        "/api/repositories/import",
        json={
            "urls": [
                str(fixture_repositories["beta"]),
                str(fixture_repositories["gamma"]),
                str(fixture_repositories["zeta"]),
                str(fixture_repositories["delta"]),
            ]
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["queued"] == 4, body
    by_name = {
        item["repository"]["name"]: item["repository"]["id"]
        for item in body["results"]
        if item["ok"]
    }
    state.update(
        {
            "beta_id": by_name["beta"],
            "gamma_id": by_name["gamma"],
            "zeta_id": by_name["zeta"],
            "delta_id": by_name["delta"],
        }
    )
    beta = _wait_repository(client, by_name["beta"])
    gamma = _wait_repository(client, by_name["gamma"])
    zeta = _wait_repository(client, by_name["zeta"])
    delta = _wait_repository(client, by_name["delta"])
    assert beta["status"] == "licence_review" and beta["license"]["spdx"] == "GPL-3.0"
    assert gamma["status"] == "licence_review" and gamma["license"]["status"] == "pending"
    assert zeta["status"] == "completed"
    assert delta["status"] == "completed"


def test_file_filtering(client, state):
    files = client.get(
        f"/api/repositories/{state['alpha_id']}/files", params={"decision": "rejected"}
    ).json()["items"]
    by_path = {item["path"]: item for item in files}
    assert by_path["app.min.js"]["reason"] == "excluded_file_type"
    assert by_path["package-lock.json"]["reason"] == "generated_lockfile"
    assert by_path[".env"]["reason"] == "sensitive_filename"
    assert by_path["assets/logo.png"]["reason"] == "excluded_file_type"
    accepted = client.get(
        f"/api/repositories/{state['alpha_id']}/files", params={"decision": "accepted"}
    ).json()["items"]
    accepted_paths = {item["path"] for item in accepted}
    assert "src/calc.py" in accepted_paths
    assert "tests/test_calc.py" in accepted_paths


def test_secret_detection(client, state):
    files = client.get(
        f"/api/repositories/{state['delta_id']}/files", params={"decision": "rejected"}
    ).json()["items"]
    reasons = {item["path"]: item["reason"] for item in files}
    assert reasons["config.py"].startswith("secret_detected"), reasons
    detail = client.get("/api/logs", params={"search": "secret"}).json()
    assert detail["total"] >= 0


def test_duplicate_detection(client, state):
    detail = client.get(f"/api/repositories/{state['alpha_id']}").json()
    assert detail["near_duplicates"] >= 1
    files = client.get(
        f"/api/repositories/{state['alpha_id']}/files", params={"decision": "rejected"}
    ).json()["items"]
    reasons = {item["path"]: item["reason"] for item in files}
    assert reasons["src/calc_copy.py"].startswith("near_duplicate_of")


def test_unknown_license_requires_owner_review(client, state):
    gamma_id = state["gamma_id"]
    denied = client.post(
        f"/api/repositories/{gamma_id}/license", json={"decision": "approved", "note": ""}
    )
    assert denied.status_code == 400
    approved = client.post(
        f"/api/repositories/{gamma_id}/license",
        json={
            "decision": "approved",
            "note": "Owner verified the fixture is public test data with no licence restrictions.",
        },
    )
    assert approved.status_code == 200
    detail = approved.json()
    assert detail["license"]["status"] == "approved"
    assert detail["status"] == "completed"
    assert detail["license"]["note"]


def test_dataset_creation(client, state):
    response = client.post(
        "/api/datasets",
        json={
            "name": "Acceptance Dataset",
            "repository_ids": [state["alpha_id"], state["gamma_id"], state["zeta_id"]],
            "categories": ["code_pretraining", "testing_debugging", "software_engineering"],
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
            "seed": 1337,
            "max_sample_tokens": 1000,
            "owner_approval_reference": "owner-acceptance-001",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    state["dataset_id"] = body["dataset"]["id"]
    state["dataset_job_id"] = body["job_id"]
    job = wait_for_job(client, body["job_id"])
    assert job["status"] == "completed", job.get("error")
    detail = client.get(f"/api/datasets/{state['dataset_id']}").json()
    assert detail["status"] == "ready"
    assert detail["records"] > 0
    assert detail["tokens"] > 0
    statistics = detail["statistics"]
    assert statistics["splits"]["train"]["records"] > 0
    assert statistics["source_repositories"], statistics
    assert any(entry["name"] for entry in statistics["license_manifest"])
    duplicates = statistics["duplicates"]
    assert duplicates["exact_duplicate_groups"] >= 1, duplicates


def test_dataset_versioning(client, state):
    response = client.post(
        "/api/datasets",
        json={
            "name": "Acceptance Dataset",
            "repository_ids": [state["alpha_id"], state["zeta_id"]],
            "max_sample_tokens": 200,
            "owner_approval_reference": "owner-acceptance-002",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    state["dataset_v2_id"] = body["dataset"]["id"]
    wait_for_job(client, body["job_id"])
    first = client.get(f"/api/datasets/{state['dataset_id']}").json()
    second = client.get(f"/api/datasets/{state['dataset_v2_id']}").json()
    assert second["version"] == first["version"] + 1
    assert second["label"] != first["label"]
    assert second["content_hash"] != first["content_hash"]


def test_dataset_provenance(client, state):
    records = client.get(
        f"/api/datasets/{state['dataset_id']}/records", params={"limit": 100}
    ).json()["records"]
    assert records
    for record in records:
        assert record["source_url"], record
        assert record["license"]
        assert record["repository_id"]
    detail = client.get(f"/api/datasets/{state['dataset_id']}").json()
    manifest_sources = detail["license_manifest"]["sources"]
    assert {source["source_name"] for source in manifest_sources} >= {"alpha", "gamma", "zeta"}


def test_train_val_test_separation(client, state):
    dataset = client.get(f"/api/datasets/{state['dataset_id']}").json()
    split_records = {}
    seen_ids = []
    for split in ("train", "validation", "test"):
        records = client.get(
            f"/api/datasets/{state['dataset_id']}/records",
            params={"split": split, "limit": 200},
        ).json()["records"]
        split_records[split] = records
        seen_ids.extend(record["sample_id"] for record in records)
    assert len(seen_ids) == len(set(seen_ids)), "a sample appears in more than one split"
    counts = {name: len(records) for name, records in split_records.items()}
    assert sum(counts.values()) == dataset["records"]
    assert counts == dataset["splits"]
    assert counts["train"] > 0
    assert counts["validation"] > 0
    audit = dataset["split_audit"]
    assert audit["targets"] == counts
    assert audit["actual"] == counts
    if audit["source_leakage_applied"]:
        repository_splits = {}
        for split, records in split_records.items():
            for record in records:
                repository_splits.setdefault(record["repository_id"], set()).add(split)
        for repository_id, splits in repository_splits.items():
            assert len(splits) == 1, f"repository {repository_id} leaked across splits"
    else:
        assert any("fell back" in note for note in audit["notes"])


def test_dataset_split_quotas_are_exact_and_exposed_by_the_api(client, state):
    from src.training.data import SplitConfig, expected_split_counts

    response = client.post(
        "/api/datasets",
        json={
            "name": "Split Quota Dataset",
            "repository_ids": [state["alpha_id"], state["gamma_id"], state["zeta_id"]],
            "train_ratio": 0.8,
            "validation_ratio": 0.1,
            "test_ratio": 0.1,
            "seed": 1337,
            "max_sample_tokens": 1000,
            "owner_approval_reference": "owner-split-audit-001",
            "prevent_source_leakage": False,
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    wait_for_job(client, body["job_id"])
    dataset = client.get(f"/api/datasets/{body['dataset']['id']}").json()
    expected = expected_split_counts(dataset["records"], SplitConfig(seed=1337))
    assert dataset["splits"] == expected
    audit = dataset["split_audit"]
    assert audit["exact"] is True
    assert audit["targets"] == expected
    assert audit["actual"] == expected
    assert audit["mode"] == "dedup_group"
    assert audit["source_leakage_applied"] is False
    seen = []
    for split, count in expected.items():
        records = client.get(
            f"/api/datasets/{dataset['id']}/records",
            params={"split": split, "limit": 200},
        ).json()
        assert records["total"] == count
        seen.extend(record["sample_id"] for record in records["records"])
    assert len(seen) == len(set(seen)) == dataset["records"]


def test_existing_tokenizer_integration(client, state):
    overview = client.get("/api/tokenizer").json()
    assert overview["vocab_size"] == 512
    assert overview["config"]["algorithm"] == "byte_level_bpe"
    assert overview["special_token_ids"]["<pad>"] == 0
    assert overview["special_token_ids"]["<eos>"] == 3
    preview = client.post(
        "/api/tokenizer/preview",
        json={"text": "def add(a, b):\n    return a + b\n"},
    ).json()
    assert preview["tokens"] > 0
    assert preview["round_trip_exact"] is True
    report = client.get(f"/api/tokenizer/dataset/{state['dataset_id']}").json()
    assert report["samples"] > 0
    assert report["sequence_length"]["mean"] > 0
    assert report["context_distribution"]["1024"]["samples"] == report["samples"]


def test_training_dataset_build(client, fixture_repositories, state):
    imported = client.post(
        "/api/repositories/import",
        json={"url": str(fixture_repositories["eta"])},
    )
    assert imported.status_code == 200, imported.text
    eta = _wait_repository(client, imported.json()["results"][0]["repository"]["id"])
    assert eta["status"] == "completed", eta
    state["eta_id"] = eta["id"]

    response = client.post(
        "/api/datasets",
        json={
            "name": "Training Dataset",
            "repository_ids": [
                state["alpha_id"],
                state["gamma_id"],
                state["zeta_id"],
                state["eta_id"],
            ],
            "max_sample_tokens": 256,
            "owner_approval_reference": "owner-acceptance-train-001",
        },
    )
    assert response.status_code == 200, response.text
    body = response.json()
    state["train_dataset_id"] = body["dataset"]["id"]
    job = wait_for_job(client, body["job_id"])
    assert job["status"] == "completed", job.get("error")
    dataset = client.get(f"/api/datasets/{state['train_dataset_id']}").json()
    assert dataset["status"] == "ready"
    assert dataset["statistics"]["token_length"]["max"] <= 256
    assert dataset["splits"]["validation"] > 0 and dataset["splits"]["test"] > 0


def test_existing_model_integration(client, state):
    models = client.get("/api/training/models").json()["items"]
    assert any(item["file"] == "phase3_reference.json" for item in models)
    preflight = client.post(
        "/api/training/preflight",
        json={
            "name": "acceptance-preflight",
            "objective": "causal_pretraining",
            "dataset_id": state["train_dataset_id"],
            "model_config_path": "configs/model/phase3_reference.json",
            "training": {"epochs": 1, "batch_size": 2, "device": "cpu"},
        },
    )
    assert preflight.status_code == 200, preflight.text
    body = preflight.json()
    assert body["model"]["parameter_count"] > 0
    assert body["model"]["pretrained_weights"] is False
    assert body["approval_required"] is True and body["starts_training"] is False
    assert body["plan"]["train_samples"] > 0
    assert body["dataset"]["licenses"]


def test_training_config_validation(client, state):
    blocked = client.post(
        "/api/training/preflight",
        json={
            "name": "blocked-objective",
            "objective": "instruction_fine_tuning",
            "dataset_id": state["train_dataset_id"],
            "model_config_path": "configs/model/phase3_reference.json",
        },
    )
    assert blocked.status_code == 200
    assert not blocked.json()["ready"]
    invalid = client.post(
        "/api/training/preflight",
        json={
            "name": "invalid-config",
            "objective": "causal_pretraining",
            "dataset_id": state["train_dataset_id"],
            "model_config_path": "configs/model/phase3_reference.json",
            "training": {"epochs": 0},
        },
    )
    assert invalid.status_code == 400


def test_training_approval_gate(client, state):
    payload = {
        "name": "acceptance-run-a",
        "objective": "causal_pretraining",
        "dataset_id": state["train_dataset_id"],
        "model_config_path": "configs/model/phase3_reference.json",
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 3e-3,
            "device": "cpu",
            "checkpoint_interval_steps": 1,
            "terminal_logging": False,
        },
    }
    unapproved = client.post(
        "/api/training/runs",
        json={**payload, "approved": False, "owner_approval_reference": "", "preflight_hash": ""},
    )
    assert unapproved.status_code == 400

    dataset = client.get(f"/api/datasets/{state['train_dataset_id']}").json()
    assert dataset["status"] == "ready"
    frozen = client.post(
        f"/api/datasets/{state['train_dataset_id']}/freeze",
        json={"reference": "owner-acceptance-freeze-001"},
    )
    assert frozen.status_code == 200
    assert frozen.json()["status"] == "frozen"

    preflight = client.post("/api/training/preflight", json=payload).json()
    assert preflight["ready"], preflight["errors"]
    stale_hash = client.post(
        "/api/training/runs",
        json={
            **payload,
            "approved": True,
            "owner_approval_reference": "owner-acceptance-003",
            "preflight_hash": "0" * 64,
        },
    )
    assert stale_hash.status_code == 400

    created = client.post(
        "/api/training/runs",
        json={
            **payload,
            "approved": True,
            "owner_approval_reference": "owner-acceptance-003",
            "preflight_hash": preflight["config_hash"],
        },
    )
    assert created.status_code == 200, created.text
    state["run_a_id"] = created.json()["run"]["id"]


def test_gpu_and_hardware_monitoring(client):
    hardware = client.get("/api/training/hardware").json()
    assert hardware["gpu"]["available"] is True
    assert hardware["gpu"]["name"]
    assert hardware["thresholds"]["vram_stop_percent"] > 0
    assert hardware["safety"]["safe"] is True


def _wait_run(client, run_id: str, timeout: float = 600.0) -> dict:
    def settled() -> bool:
        status = client.get(f"/api/training/runs/{run_id}/status").json()
        return status["run"]["status"] in {"completed", "stopped", "failed"}

    wait_for(settled, timeout=timeout, message=f"run {run_id}")
    return client.get(f"/api/training/runs/{run_id}/status").json()


def test_checkpoint_saving_and_training_metrics(client, state):
    status = _wait_run(client, state["run_a_id"])
    assert status["run"]["status"] == "completed", status["run"]["error"]
    assert status["run"]["current_step"] > 0
    assert status["run"]["tokens_seen"] > 0
    assert status["run"]["latest_loss"] is not None
    assert status["metrics"], "no training metrics were recorded"
    checkpoints = client.get(
        "/api/checkpoints", params={"run_id": state["run_a_id"]}
    ).json()["items"]
    assert checkpoints, "no checkpoints were registered"
    assert all(checkpoint["verified"] for checkpoint in checkpoints)
    state["checkpoint_id"] = checkpoints[0]["id"]
    state["checkpoint_path"] = checkpoints[0]["path"]


def test_checkpoint_recovery_and_resume(client, state):
    verified = client.post(f"/api/checkpoints/{state['checkpoint_id']}/verify")
    assert verified.status_code == 200
    assert verified.json()["integrity"]["ok"] is True
    resume = client.get(f"/api/checkpoints/{state['checkpoint_id']}/resume-info").json()
    assert resume["training_config"]["epochs"] == 1
    assert resume["dataset_id"] == state["train_dataset_id"]
    payload = {
        "name": "acceptance-run-resume",
        "objective": "causal_pretraining",
        "dataset_id": state["train_dataset_id"],
        "model_config_path": "configs/model/phase3_reference.json",
        "training": {
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 3e-3,
            "device": "cpu",
            "checkpoint_interval_steps": 1,
            "terminal_logging": False,
        },
        "resume_from": state["checkpoint_id"],
    }
    preflight = client.post("/api/training/preflight", json=payload).json()
    assert preflight["ready"], preflight["errors"]
    created = client.post(
        "/api/training/runs",
        json={
            **payload,
            "approved": True,
            "owner_approval_reference": "owner-acceptance-resume-001",
            "preflight_hash": preflight["config_hash"],
        },
    )
    assert created.status_code == 200, created.text
    state["run_resume_id"] = created.json()["run"]["id"]
    status = _wait_run(client, state["run_resume_id"])
    assert status["run"]["status"] == "completed", status["run"]["error"]
    assert status["run"]["resume_from"] == state["checkpoint_path"]


def test_training_stop_saves_checkpoint(client, state):
    payload = {
        "name": "acceptance-run-stop",
        "objective": "causal_pretraining",
        "dataset_id": state["train_dataset_id"],
        "model_config_path": "configs/model/phase3_reference.json",
        "training": {
            "epochs": 12,
            "batch_size": 2,
            "learning_rate": 3e-3,
            "device": "cpu",
            "checkpoint_interval_steps": 1,
            "terminal_logging": False,
        },
    }
    preflight = client.post("/api/training/preflight", json=payload).json()
    assert preflight["ready"], preflight["errors"]
    created = client.post(
        "/api/training/runs",
        json={
            **payload,
            "approved": True,
            "owner_approval_reference": "owner-acceptance-stop-001",
            "preflight_hash": preflight["config_hash"],
        },
    )
    assert created.status_code == 200, created.text
    run_id = created.json()["run"]["id"]
    state["run_stop_id"] = run_id

    def running() -> bool:
        return (
            client.get(f"/api/training/runs/{run_id}/status").json()["run"]["status"]
            == "running"
        )

    wait_for(running, timeout=120.0, message="run to start")
    stopped = client.post(f"/api/training/runs/{run_id}/stop", json={"reason": "Acceptance stop"})
    assert stopped.status_code == 200, stopped.text
    status = _wait_run(client, run_id)
    assert status["run"]["status"] in {"stopped", "completed"}
    if status["run"]["status"] == "stopped":
        assert status["run"]["stop_reason"]
        checkpoints = client.get("/api/checkpoints", params={"run_id": run_id}).json()["items"]
        assert checkpoints, "a stopped run must still save a checkpoint"


def test_evaluation_reporting(client, state):
    evaluation = client.post(
        "/api/evaluation",
        json={"checkpoint_id": state["checkpoint_id"], "fixture_set": "core_v1"},
    )
    assert evaluation.status_code == 200, evaluation.text
    evaluation_id = evaluation.json()["id"]
    wait_for(
        lambda: client.get(f"/api/evaluation/{evaluation_id}").json()["status"]
        in {"completed", "failed"},
        timeout=600.0,
        message="evaluation",
    )
    detail = client.get(f"/api/evaluation/{evaluation_id}").json()
    assert detail["status"] == "completed", detail["error"]
    results = detail["results"]
    assert results["fixtures_total"] >= 10
    assert results["validation_loss"] is not None
    assert results["exact_match_rate"] is not None
    assert results["unit_test_pass_rate"] is None
    assert results["execution"]["executed"] is False
    assert results["contamination"]["checked"] is True
    assert results["contamination"]["clean"] is True
    assert results["categories"]["code_completion"]["fixtures"] >= 2
    approval = client.post(
        f"/api/evaluation/{evaluation_id}/approve",
        json={"reference": "owner-acceptance-eval-001"},
    )
    if results["thresholds"]["passed"]:
        assert approval.status_code == 200
        state["approved_evaluation_checkpoint"] = state["checkpoint_id"]
    else:
        assert approval.status_code == 400
    state["evaluation_id"] = evaluation_id


def test_checkpoint_promotion_requires_approved_evaluation(client, state):
    promotion = client.post(
        f"/api/checkpoints/{state['checkpoint_id']}/promote",
        json={"reference": "owner-acceptance-promote-001"},
    )
    if state.get("approved_evaluation_checkpoint") == state["checkpoint_id"]:
        assert promotion.status_code == 200
        assert promotion.json()["promoted"] is True
    else:
        assert promotion.status_code == 400


def test_app_restart_persistence(client, state):
    from fastapi.testclient import TestClient

    from app.main import app

    before = client.get("/api/repositories").json()
    with TestClient(app) as restarted:
        after = restarted.get("/api/repositories").json()
        assert after["total"] == before["total"]
        assert restarted.get(f"/api/repositories/{state['alpha_id']}").json()["status"] == "completed"
        dataset = restarted.get(f"/api/datasets/{state['train_dataset_id']}").json()
        assert dataset["status"] == "frozen"
        runs = restarted.get("/api/training/runs").json()["items"]
        assert any(run["id"] == state["run_a_id"] for run in runs)
        checkpoints = restarted.get("/api/checkpoints").json()["items"]
        assert any(path == state["checkpoint_path"] for path in [item["path"] for item in checkpoints])


def test_tokenizer_candidate_experiment(client, state):
    candidate = client.post(
        "/api/tokenizer/candidates",
        json={"vocab_size": 1024, "dataset_id": state["dataset_id"]},
    )
    assert candidate.status_code == 200, candidate.text
    body = candidate.json()
    wait_for_job(client, body["job_id"], timeout=600.0)
    detail = client.get(f"/api/tokenizer/candidates/{body['candidate']['id']}").json()
    assert detail["status"] == "ready", detail["error"]
    assert detail["statistics"]["vocab_size"] >= 256
    active = client.get("/api/tokenizer").json()
    assert active["vocab_size"] == 512, "the active tokenizer must not change automatically"


def test_settings_endpoint_roundtrip(client):
    current = client.get("/api/settings").json()
    updated = client.put(
        "/api/settings",
        json={"limits": {"max_repository_mb": current["limits"]["max_repository_mb"]}},
    )
    assert updated.status_code == 200
    assert updated.json()["limits"]["max_repository_mb"] == current["limits"]["max_repository_mb"]
    rejected = client.put("/api/settings", json={"limits": {"no_such_field": 1}})
    assert rejected.status_code == 400


def test_logs_and_jobs_available(client):
    logs = client.get("/api/logs", params={"limit": 50}).json()
    assert logs["total"] > 0
    jobs = client.get("/api/jobs").json()
    assert jobs["items"]
    for log in logs["items"][:20]:
        assert "password" not in str(log.get("details", "")).lower()


def test_dataset_category_allowlist(client, state):
    from app.services.dataset_service import DATASET_CATEGORIES

    assert "instruction_training" in DATASET_CATEGORIES
    rejected = client.post(
        "/api/datasets",
        json={
            "name": "Invalid Category Dataset",
            "repository_ids": [state["alpha_id"]],
            "categories": ["fabricated_instruction_pairs"],
            "owner_approval_reference": "owner-acceptance-003",
        },
    )
    assert rejected.status_code == 400, rejected.text
    assert "Unknown dataset categories" in rejected.text