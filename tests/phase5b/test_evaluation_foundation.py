from __future__ import annotations

import json
from pathlib import Path

import torch

from src.evaluation import (
    EvaluationTask,
    assert_evaluation_separation,
    run_evaluation,
    validate_evaluation_tasks,
)
from src.model import DecoderOnlyTransformer, ModelConfig
from src.training.data import PreparedSample

ROOT = Path(__file__).resolve().parents[2]


def _evaluation_tasks() -> tuple[EvaluationTask, ...]:
    return tuple(
        EvaluationTask.from_dict(json.loads(line))
        for line in (ROOT / "configs/evaluation/phase5b_synthetic_tasks.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def test_evaluation_fixture_is_test_only_and_provenance_valid() -> None:
    manifest = __import__("src.training.data", fromlist=["DatasetManifest"]).DatasetManifest.load(
        ROOT / "configs/data/phase5b_evaluation_manifest.json"
    )
    tasks = validate_evaluation_tasks(_evaluation_tasks(), manifest, expected_split="test")
    assert len(tasks) == 8
    assert all(task.evaluation_only and task.split_id == "test" for task in tasks)


def test_evaluation_separation_detects_exact_and_near_leakage() -> None:
    task = _evaluation_tasks()[0]
    exact_text = task.content_text()
    training = PreparedSample(
        sample_id="training-copy",
        source_id="source",
        text=exact_text,
        content_sha256="0" * 64,
        metadata={},
        preprocessing_version="test",
    )
    report = assert_evaluation_separation([training], [task])
    assert not report.passed
    assert report.findings[0].leakage_type == "exact"

    near_training = PreparedSample(
        sample_id="training-near-copy",
        source_id="source",
        text=exact_text.replace("explicit requirements", "requirements"),
        content_sha256="1" * 64,
        metadata={},
        preprocessing_version="test",
    )
    near_report = assert_evaluation_separation([near_training], [task], near_duplicate_threshold=0.8)
    assert not near_report.passed
    assert near_report.findings[0].leakage_type == "near"


def test_baseline_runner_is_reproducible(phase4_tokenizer, tmp_path) -> None:
    config = ModelConfig(
        num_layers=1,
        num_heads=2,
        embedding_dim=16,
        feed_forward_dim=32,
        max_sequence_length=64,
        dropout=0.0,
        seed=77,
        device="cpu",
    ).resolve(phase4_tokenizer.vocab_size, phase4_tokenizer.special_token_id("<pad>"))
    model = DecoderOnlyTransformer(config)
    task = EvaluationTask.create(
        task_id="deterministic",
        task_type="code_generation",
        task_category="code_generation",
        prompt="x",
        source_id="source",
        license_record_id="license",
        evaluation_version="test-v1",
        split_id="test",
        checker="non_empty",
    )
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save({"test": True}, checkpoint)
    first = run_evaluation(model, phase4_tokenizer, [task], checkpoint_path=checkpoint, decoding={"max_new_tokens": 2})
    second = run_evaluation(model, phase4_tokenizer, [task], checkpoint_path=checkpoint, decoding={"max_new_tokens": 2})
    first_result = first.to_dict()["results"][0]
    second_result = second.to_dict()["results"][0]
    assert first_result["generated_output"] == second_result["generated_output"]
    assert first_result["passed"] == second_result["passed"]
    assert first_result["failure_category"] == second_result["failure_category"]
    assert first.checkpoint_sha256 == second.checkpoint_sha256
