"""Contamination-aware evaluation records and reproducible model evaluation."""

from .runner import (
    EvaluationRun,
    EvaluationTask,
    EvaluationTaskError,
    LeakageFinding,
    LeakageReport,
    EvaluationResult,
    assert_evaluation_separation,
    run_evaluation,
    validate_evaluation_tasks,
)

__all__ = [
    "EvaluationResult",
    "EvaluationRun",
    "EvaluationTask",
    "EvaluationTaskError",
    "LeakageFinding",
    "LeakageReport",
    "assert_evaluation_separation",
    "run_evaluation",
    "validate_evaluation_tasks",
]
