"""Provenance, quality, deduplication, splitting, and streaming data tools."""

from .contamination import (
    ContaminationIndex,
    DEFAULT_THRESHOLD,
    build_contamination_index,
)
from .deduplication import (
    DeduplicationConfig,
    DeduplicationResult,
    deduplicate_samples,
)
from .coding import (
    CodingQualityConfig,
    CodingQualityIssue,
    CodingQualityReport,
    CodingSchemaError,
    CodingTaskRecord,
    load_coding_jsonl,
    validate_coding_record,
    validate_coding_jsonl,
    validate_coding_records,
)
from .manifest import DatasetManifest, LicenseRecord, SourceRecord
from .preprocessing import (
    PreparedSample,
    PreprocessingConfig,
    PreprocessingReport,
    preprocess_jsonl,
)
from .splitting import (
    SplitAssignment,
    SplitConfig,
    expected_split_counts,
    split_samples,
)
from .streaming import TokenBatch, iter_prepared_samples, iter_token_batches

__all__ = [
    "ContaminationIndex",
    "DatasetManifest",
    "DEFAULT_THRESHOLD",
    "CodingQualityConfig",
    "CodingQualityIssue",
    "CodingQualityReport",
    "CodingSchemaError",
    "CodingTaskRecord",
    "DeduplicationConfig",
    "DeduplicationResult",
    "LicenseRecord",
    "PreparedSample",
    "PreprocessingConfig",
    "PreprocessingReport",
    "SourceRecord",
    "SplitAssignment",
    "SplitConfig",
    "TokenBatch",
    "build_contamination_index",
    "deduplicate_samples",
    "expected_split_counts",
    "iter_prepared_samples",
    "iter_token_batches",
    "load_coding_jsonl",
    "preprocess_jsonl",
    "split_samples",
    "validate_coding_record",
    "validate_coding_jsonl",
    "validate_coding_records",
]
