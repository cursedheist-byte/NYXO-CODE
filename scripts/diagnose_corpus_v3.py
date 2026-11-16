"""Pre-training diagnostic for corpus v3.

Verifies the owner-approved Cycle 4 requirements before any training starts:
EOS placement, sequence boundaries, tokenizer round-trip, indentation, and
repository-level vs record-level splits. It reads only, never mutates the
dataset, and never executes repository code.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import statistics
import sys
import textwrap
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer import NyxoTokenizer  # noqa: E402

DATASET = ROOT / "studio/workspace/datasets/nyxo-code-corpus-v3-8k"
TOKENIZER_DIR = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
REPOS_DIR = ROOT / "studio/workspace/repos"
OUTPUT = ROOT / "docs/evaluation/corpus_v3_diagnostic.json"
MARKDOWN = ROOT / "docs/PHASE_7_CORPUS_V3_DIAGNOSTIC.md"
EXPECTED_REPO_SPLIT = {"train": 24, "validation": 18, "test": 18}
SUSPICIOUS_END_CHARS = set(",+-*/\\=([{:&|")
SUSPICIOUS_WORDS = ("and", "or", "not", "return", "yield", "await", "=>", "\\")


def _sample_tail(text: str, line_count: int) -> str:
    lines = text.rstrip("\n").splitlines()
    if line_count <= 0:
        return ""
    return "\n".join(lines[-line_count:])


def _span_matches(actual: str, expected: str) -> bool:
    """Compare a stored unit tail with its source span.

    TypeScript nodes start after leading trivia, so the first line of the
    stored text may omit indentation; the last line may omit a trailing
    comment. Every interior line must match exactly.
    """

    actual_lines = actual.rstrip("\n").splitlines()
    expected_lines = expected.rstrip("\n").splitlines()
    if len(actual_lines) != len(expected_lines) or not actual_lines:
        return False
    first_actual = actual_lines[0].strip()
    first_expected = expected_lines[0].strip()
    if len(actual_lines) == 1:
        # A node on a single source line is a slice of that line, not the
        # whole line (common in one-line files and compact fixtures).
        return bool(first_actual) and first_actual in first_expected
    if first_actual != first_expected and not first_expected.endswith(first_actual):
        return False
    if actual_lines[1:-1] != expected_lines[1:-1]:
        return False
    last_actual = actual_lines[-1].strip()
    last_expected = expected_lines[-1].strip()
    return last_expected == last_actual or last_expected.startswith(last_actual)


def _read_source_lines(source_id: str, relative_path: str) -> list[str] | None:
    path = REPOS_DIR / source_id / "repo" / relative_path
    if not path.is_file():
        return None
    try:
        if path.suffix.lower() == ".py":
            import tokenize

            try:
                with tokenize.open(path) as handle:
                    return handle.read().splitlines()
            except (SyntaxError, UnicodeDecodeError, LookupError, OSError):
                pass
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return None


def _reservoir_add(reservoir: list[Any], item: Any, seen: int, limit: int, rng: random.Random) -> None:
    if len(reservoir) < limit:
        reservoir.append(item)
        return
    index = rng.randint(0, seen - 1)
    if index < limit:
        reservoir[index] = item


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_DIR)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--markdown", type=Path, default=MARKDOWN)
    parser.add_argument("--token-samples-per-split", type=int, default=5_000)
    parser.add_argument("--source-samples-per-language", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=20261106)
    args = parser.parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")
    pad = tokenizer.special_token_id("<pad>")

    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    split_assignment = json.loads((args.dataset / "split_assignment.json").read_text(encoding="utf-8"))
    statistics_doc = json.loads((args.dataset / "statistics.json").read_text(encoding="utf-8"))

    source_to_split = split_assignment["source_to_split"]
    repo_counts = Counter(source_to_split.values())
    sample_source_splits: dict[str, Counter] = defaultdict(Counter)
    for sample_id, split in split_assignment["sample_to_split"].items():
        sample_source_splits[sample_id.split(":")[0]][split] += 1
    spanning_sources = {
        source_id: dict(counts)
        for source_id, counts in sample_source_splits.items()
        if len(counts) != 1
    }
    sources_by_split: dict[str, list[str]] = defaultdict(list)
    for source_id, split in source_to_split.items():
        sources_by_split[split].append(source_id)

    checks: dict[str, Any] = {}
    checks["repo_split_matches_24_18_18"] = {
        "passed": dict(repo_counts) == EXPECTED_REPO_SPLIT,
        "observed": dict(repo_counts),
        "expected": EXPECTED_REPO_SPLIT,
    }
    checks["no_source_spans_splits"] = {
        "passed": (
            not spanning_sources
            and all(
                source_id in source_to_split
                and counts.most_common(1)[0][0] == source_to_split[source_id]
                for source_id, counts in sample_source_splits.items()
            )
        ),
        "sources_with_records": len(sample_source_splits),
        "sources_assigned": len(source_to_split),
        "sources_without_records": sorted(set(source_to_split) - set(sample_source_splits)),
        "spanning": spanning_sources,
    }
    checks["repo_counts_match_split_assignment"] = {
        "passed": dict(repo_counts) == split_assignment.get("counts", {}).get("repositories"),
        "observed": dict(repo_counts),
        "recorded": split_assignment.get("counts", {}).get("repositories"),
    }

    token_stats: dict[str, Counter] = {split: Counter() for split in ("train", "validation", "test")}
    token_lengths: dict[str, list[int]] = {split: [] for split in ("train", "validation", "test")}
    kind_counts: Counter = Counter()
    language_counts: Counter = Counter()
    indentation: Counter = Counter()
    source_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    source_seen: Counter = Counter()
    boundary_failures: list[dict[str, Any]] = []
    python_parse_failures: list[dict[str, Any]] = []
    tokenizer_failures: list[dict[str, Any]] = []
    span_failures: list[dict[str, Any]] = []
    span_failure_count = 0
    split_mismatches: list[dict[str, Any]] = []
    duplicate_sample_ids: list[str] = []
    seen_sample_ids: set[str] = set()
    fit_spans: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    oversize_records: list[dict[str, Any]] = []
    total_records = 0
    total_tokens = 0
    total_eos = 0
    suspicious_end = 0
    not_newline_end = 0
    python_total = 0
    js_ts_total = 0
    python_parse_ok = 0
    js_ts_complete = 0
    docstring_units = 0
    docstring_total = 0
    context_indented_units = 0
    mixed_scope_units = 0
    rng = random.Random(args.seed)
    started = time.perf_counter()

    previous_source: str | None = None
    for split in ("train", "validation", "test"):
        path = args.dataset / f"{split}.jsonl"
        seen = 0
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                metadata = record["metadata"]
                seen += 1
                total_records += 1
                sample_id = record["sample_id"]
                if sample_id in seen_sample_ids:
                    duplicate_sample_ids.append(sample_id)
                seen_sample_ids.add(sample_id)
                if metadata.get("split") != split:
                    split_mismatches.append({"sample_id": sample_id, "file": split, "metadata": metadata.get("split")})
                if not metadata.get("fits_context", False):
                    split_mismatches.append({"sample_id": sample_id, "file": split, "fits_context": False})
                source_split = source_to_split.get(record["source_id"])
                if source_split != split:
                    split_mismatches.append(
                        {"sample_id": sample_id, "file": split, "source_split": source_split}
                    )

                text = record["text"]
                unit_text = _sample_tail(text, int(metadata["line_count"]))
                language = metadata["programming_language"]
                kind = metadata["content_type"]
                language_counts[language] += 1
                kind_counts[kind] += 1

                if not text.endswith("\n"):
                    not_newline_end += 1
                lines = text.rstrip("\n").splitlines()
                last_line = lines[-1].rstrip() if lines else ""
                last_char = last_line[-1:] if last_line else ""
                if language == "python":
                    # Strip a trailing comment before judging the boundary. A
                    # bare `return`/`yield` is a complete statement, so the word
                    # list is applied only to non-Python units.
                    check_line = last_line.split("#", 1)[0].rstrip()
                    suspicious = check_line[-1:] in SUSPICIOUS_END_CHARS or check_line.endswith(
                        ("and", "or", "not", "\\")
                    )
                else:
                    check_line = last_line
                    suspicious = last_char in SUSPICIOUS_END_CHARS or check_line.endswith(SUSPICIOUS_WORDS)
                if suspicious:
                    suspicious_end += 1
                    if len(boundary_failures) < 20:
                        boundary_failures.append(
                            {
                                "sample_id": sample_id,
                                "language": language,
                                "kind": kind,
                                "path": metadata["path"],
                                "last_line": last_line[-160:],
                            }
                        )

                indented_lines = sum(
                    1 for unit_line in unit_text.splitlines() if unit_line[:1] in {" ", "\t"}
                )
                indentation[f"{language}:{kind}:indented"] += 1 if indented_lines else 0
                indentation[f"{language}:{kind}:total"] += 1
                if language == "python":
                    indentation["python:all:indented"] += 1 if indented_lines else 0
                    indentation["python:all:total"] += 1
                    if int(metadata.get("context_import_lines") or 0) > 0 and unit_text[:1].isspace():
                        context_indented_units += 1
                if (
                    int(metadata.get("context_import_lines") or 0) > 0
                    and (unit_text[:1].isspace() or kind in {"method", "constructor", "getter", "setter"})
                ):
                    mixed_scope_units += 1

                if language == "python":
                    python_total += 1
                    candidate = textwrap.dedent(unit_text) if unit_text[:1].isspace() else unit_text
                    docstring_total += 1
                    try:
                        parsed = ast.parse(candidate)
                        python_parse_ok += 1
                        first = parsed.body[0] if parsed.body else None
                        if isinstance(first, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and first.body:
                            doc = first.body[0]
                            if isinstance(doc, ast.Expr) and isinstance(doc.value, ast.Constant) and isinstance(doc.value.value, str):
                                docstring_units += 1
                    except (SyntaxError, ValueError) as exc:
                        if len(python_parse_failures) < 20:
                            python_parse_failures.append(
                                {
                                    "sample_id": sample_id,
                                    "kind": kind,
                                    "path": metadata["path"],
                                    "error": f"{type(exc).__name__}: {exc}",
                                    "excerpt": unit_text[-300:],
                                }
                            )
                else:
                    js_ts_total += 1
                    docstring_total += 1
                    if unit_text.lstrip().startswith("/**"):
                        docstring_units += 1
                    if last_char in {"}", ";"}:
                        js_ts_complete += 1

                # Token-level checks on a deterministic reservoir.
                token_stats[split]["records"] += 1
                token_lengths[split].append(int(metadata["token_count_with_special"]))
                total_tokens += int(metadata["content_tokens"])
                total_eos += 1
                record_index = seen
                if token_stats[split]["sampled"] < args.token_samples_per_split:
                    _check_record_tokens(
                        record, tokenizer, bos, eos, pad,
                        token_stats[split], tokenizer_failures,
                    )
                else:
                    j = rng.randint(0, record_index - 1)
                    if j < args.token_samples_per_split:
                        _check_record_tokens(
                            record, tokenizer, bos, eos, pad,
                            token_stats[split], tokenizer_failures,
                        )

                # Source-span verification reservoir, per language.
                source_seen[language] += 1
                reservoir = source_samples[language]
                if len(reservoir) < args.source_samples_per_language:
                    reservoir.append(record)
                else:
                    j = rng.randint(0, source_seen[language] - 1)
                    if j < args.source_samples_per_language:
                        reservoir[j] = record

                fit_spans[(record["source_id"], metadata["path"])].append(
                    (int(metadata["start_line"]), int(metadata["end_line"]))
                )

        checks[f"{split}_records"] = {"passed": seen > 0, "records": seen}

        # Verify a reservoir of source spans for this split.
        for language, records in source_samples.items():
            for record in records:
                metadata = record["metadata"]
                if metadata.get("split") != split:
                    continue
                source_lines = _read_source_lines(record["source_id"], metadata["path"])
                if source_lines is None:
                    span_failure_count += 1
                    if len(span_failures) < 20:
                        span_failures.append({"sample_id": record["sample_id"], "error": "source_missing"})
                    continue
                start = int(metadata["start_line"])
                end = int(metadata["end_line"])
                if start < 1 or end > len(source_lines) or end < start:
                    span_failure_count += 1
                    if len(span_failures) < 20:
                        span_failures.append(
                            {"sample_id": record["sample_id"], "error": "line_range_out_of_bounds",
                             "start": start, "end": end, "source_lines": len(source_lines)}
                        )
                    continue
                expected = "\n".join(source_lines[start - 1 : end])
                actual = _sample_tail(record["text"], int(metadata["line_count"]))
                if not _span_matches(actual, expected):
                    span_failure_count += 1
                    if len(span_failures) < 20:
                        span_failures.append(
                            {
                                "sample_id": record["sample_id"],
                                "error": "source_slice_mismatch",
                                "path": metadata["path"],
                                "start": start,
                                "end": end,
                                "expected_tail": expected[-200:],
                                "actual_tail": actual[-200:],
                            }
                        )

    # Oversize records are retained separately and must not be trained on.
    oversize_path = args.dataset / "oversize.jsonl"
    oversize_total = 0
    nested_recoverable = 0
    oversize_tokens: list[int] = []
    with oversize_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            metadata = record["metadata"]
            oversize_total += 1
            oversize_tokens.append(int(metadata["token_count_with_special"]))
            if metadata.get("fits_context", True):
                split_mismatches.append(
                    {"sample_id": record["sample_id"], "file": "oversize", "fits_context": True}
                )
            spans = fit_spans.get((record["source_id"], metadata["path"]), [])
            start = int(metadata["start_line"])
            end = int(metadata["end_line"])
            if any(fit_start >= start and fit_end <= end for fit_start, fit_end in spans):
                nested_recoverable += 1
            if len(oversize_records) < 5:
                oversize_records.append(
                    {
                        "sample_id": record["sample_id"],
                        "language": metadata["programming_language"],
                        "kind": metadata["content_type"],
                        "path": metadata["path"],
                        "start_line": start,
                        "end_line": end,
                        "token_count_with_special": metadata["token_count_with_special"],
                    }
                )

    # Aggregate checks.
    sampled_total = sum(token_stats[split]["sampled"] for split in token_stats)
    bos_eos_ok = sum(token_stats[split]["bos_eos_ok"] for split in token_stats)
    roundtrip_ok = sum(token_stats[split]["roundtrip_ok"] for split in token_stats)
    count_match = sum(token_stats[split]["count_match"] for split in token_stats)
    checks["token_sample"] = {
        "passed": (
            sampled_total > 0
            and bos_eos_ok == sampled_total
            and roundtrip_ok / sampled_total >= 0.999
            and count_match == sampled_total
        ),
        "sampled": sampled_total,
        "bos_eos_ok": bos_eos_ok,
        "roundtrip_ok": roundtrip_ok,
        "metadata_token_count_match": count_match,
    }
    checks["no_internal_eos"] = {
        "passed": sum(token_stats[split]["internal_special"] for split in token_stats) == 0,
        "internal_special_samples": sum(token_stats[split]["internal_special"] for split in token_stats),
    }
    checks["python_units_reparse"] = {
        "passed": python_total == 0 or python_parse_ok / python_total >= 0.995,
        "parsed": python_parse_ok,
        "total": python_total,
        "rate": round(python_parse_ok / python_total, 6) if python_total else None,
    }
    checks["js_ts_units_complete"] = {
        "passed": js_ts_total == 0 or js_ts_complete / js_ts_total >= 0.995,
        "complete": js_ts_complete,
        "total": js_ts_total,
        "rate": round(js_ts_complete / js_ts_total, 6) if js_ts_total else None,
    }
    checks["source_span_sample"] = {
        "passed": span_failure_count == 0,
        "failures": span_failure_count,
        "sampled": sum(len(v) for v in source_samples.values()),
        "sample_failures": span_failures,
    }
    checks["split_consistency"] = {
        "passed": not split_mismatches and not duplicate_sample_ids,
        "mismatches": len(split_mismatches),
        "duplicate_sample_ids": len(duplicate_sample_ids),
    }
    checks["boundary_endings"] = {
        "passed": suspicious_end / max(total_records, 1) <= 0.01,
        "suspicious_end": suspicious_end,
        "not_newline_end": not_newline_end,
        "total": total_records,
        "rate": round(suspicious_end / max(total_records, 1), 6),
    }
    checks["fit_rate"] = {
        "passed": True,
        "trainable_records": total_records,
        "oversize_records": oversize_total,
        "fit_rate": round(total_records / max(total_records + oversize_total, 1), 6),
        "warning": total_records / max(total_records + oversize_total, 1) < 0.60,
    }
    observed_records = {split: token_stats[split]["records"] for split in token_stats}
    expected_records = split_assignment.get("counts", {}).get("records", {})
    checks["record_counts_match_split_assignment"] = {
        "passed": observed_records == expected_records,
        "observed": observed_records,
        "expected": expected_records,
    }
    python_indented = indentation["python:all:indented"]
    python_indent_total = indentation["python:all:total"]
    checks["python_indentation_preserved"] = {
        "passed": python_indent_total == 0 or python_indented / python_indent_total >= 0.90,
        "indented_units": python_indented,
        "total_python_units": python_indent_total,
        "rate": round(python_indented / python_indent_total, 6) if python_indent_total else None,
    }
    checks["no_mixed_scope_context"] = {
        "passed": mixed_scope_units == 0,
        "units_with_context_on_indented_or_member_unit": mixed_scope_units,
    }

    tlen = [length for split in token_lengths for length in token_lengths[split]]
    tlen_sorted = sorted(tlen)
    metrics = {
        "repo_level_split": dict(repo_counts),
        "record_level_split": {split: token_stats[split]["records"] for split in token_stats},
        "records_including_oversize": total_records + oversize_total,
        "trainable_tokens": total_tokens,
        "token_length_with_special": {
            "count": len(tlen),
            "median": statistics.median(tlen) if tlen else None,
            "p90": tlen_sorted[int(len(tlen_sorted) * 0.9)] if tlen_sorted else None,
            "p99": tlen_sorted[int(len(tlen_sorted) * 0.99)] if tlen_sorted else None,
            "max": max(tlen) if tlen else None,
        },
        "eos_density_per_1k_tokens": round(total_eos / max(total_tokens, 1) * 1000, 4),
        "units_by_language": dict(language_counts),
        "units_by_kind": dict(kind_counts),
        "docstring_coverage": {
            "units_with_docstring": docstring_units,
            "units_checked": docstring_total,
            "rate": round(docstring_units / docstring_total, 4) if docstring_total else None,
        },
        "context_prefixed_indented_python_units": context_indented_units,
        "context_prefixed_indented_python_rate": round(
            context_indented_units / max(python_indent_total, 1), 4
        ),
        "indentation": {
            f"{language}:{kind}": {
                "with_indented_lines": indentation[f"{language}:{kind}:indented"],
                "total": indentation[f"{language}:{kind}:total"],
                "rate": round(
                    indentation[f"{language}:{kind}:indented"]
                    / max(indentation[f"{language}:{kind}:total"], 1),
                    4,
                ),
            }
            for language in sorted({key.split(":")[0] for key in indentation if key.endswith(":total")})
            for kind in sorted(
                {
                    key.split(":")[1]
                    for key in indentation
                    if key.endswith(":total") and key.split(":")[0] == language
                }
            )
        },
        "oversize": {
            "records": oversize_total,
            "tokens_median": statistics.median(oversize_tokens) if oversize_tokens else None,
            "tokens_max": max(oversize_tokens) if oversize_tokens else None,
            "nested_fit_unit_recoverable": nested_recoverable,
            "nested_fit_unit_rate": round(nested_recoverable / max(oversize_total, 1), 4),
            "sample": oversize_records,
        },
        "statistics_document_fit_rate": statistics_doc.get("fit_rate"),
    }

    passed = all(check.get("passed", False) for check in checks.values())
    report = {
        "dataset": "nyxo-code-corpus-v3-8k",
        "tokenizer": {
            "version": tokenizer.config.version,
            "vocab_size": tokenizer.vocab_size,
            "bos_id": bos,
            "eos_id": eos,
            "pad_id": pad,
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "passed": passed,
        "checks": checks,
        "metrics": metrics,
        "failures": {
            "tokenizer": tokenizer_failures[:20],
            "boundary": boundary_failures,
            "python_parse": python_parse_failures,
            "source_span": span_failures,
            "split": split_mismatches[:20],
            "duplicate_sample_ids": duplicate_sample_ids[:20],
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    markdown = _markdown(report)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.write_text(markdown, encoding="utf-8")

    print(json.dumps({"event": "diagnostic_done", "passed": passed, "output": str(args.output)}, indent=2), flush=True)
    if not passed:
        print(json.dumps(report["checks"], indent=2), flush=True)
        return 1
    return 0


def _check_record_tokens(
    record: dict[str, Any],
    tokenizer: NyxoTokenizer,
    bos: int,
    eos: int,
    pad: int,
    counter: Counter,
    failures: list[dict[str, Any]],
) -> None:
    text = record["text"]
    ids = tokenizer.encode(text, add_special_tokens=True)
    counter["sampled"] += 1
    ok = bool(ids) and ids[0] == bos and ids[-1] == eos
    internal = sum(1 for token in ids[1:-1] if token in {bos, eos, pad})
    if internal:
        counter["internal_special"] += 1
    if ok:
        counter["bos_eos_ok"] += 1
    else:
        if len(failures) < 20:
            failures.append({"sample_id": record["sample_id"], "error": "bos_eos", "first": ids[:3], "last": ids[-3:]})
    decoded = tokenizer.decode(ids[1:-1])
    if decoded == text:
        counter["roundtrip_ok"] += 1
    elif len(failures) < 20:
        failures.append(
            {
                "sample_id": record["sample_id"],
                "error": "roundtrip",
                "expected_tail": text[-120:],
                "decoded_tail": decoded[-120:],
            }
        )
    if len(ids) == int(record["metadata"]["token_count_with_special"]):
        counter["count_match"] += 1
    elif len(failures) < 20:
        failures.append(
            {
                "sample_id": record["sample_id"],
                "error": "token_count_mismatch",
                "encoded": len(ids),
                "metadata": record["metadata"]["token_count_with_special"],
            }
        )


def _markdown(report: dict[str, Any]) -> str:
    checks = report["checks"]
    metrics = report["metrics"]
    lines = [
        "# Phase 7 — Corpus v3 pre-training diagnostic",
        "",
        f"Generated: {report['created_at']}",
        f"Overall: **{'PASS' if report['passed'] else 'FAIL'}**",
        "",
        "## Checks",
        "",
        "| Check | Result |",
        "| --- | --- |",
    ]
    for name, check in checks.items():
        lines.append(f"| `{name}` | {'PASS' if check.get('passed') else 'FAIL'} |")
    lines.extend(
        [
            "",
            "## Measured data",
            "",
            f"- Repository-level split: `{metrics['repo_level_split']}`",
            f"- Record-level split: `{metrics['record_level_split']}`",
            f"- Oversize retained (not trained): {metrics['oversize']['records']} "
            f"({metrics['oversize']['nested_fit_unit_recoverable']} contain a nested unit that fits)",
            f"- Trainable tokens: {metrics['trainable_tokens']:,}",
            f"- Token length median / p90 / p99 / max: "
            f"{metrics['token_length_with_special']['median']} / "
            f"{metrics['token_length_with_special']['p90']} / "
            f"{metrics['token_length_with_special']['p99']} / "
            f"{metrics['token_length_with_special']['max']}",
            f"- EOS density: {metrics['eos_density_per_1k_tokens']} per 1k tokens",
            f"- Units by language: `{metrics['units_by_language']}`",
            f"- Units by kind: `{metrics['units_by_kind']}`",
            f"- Units with a real docstring/JSDoc: {metrics['docstring_coverage']['units_with_docstring']} "
            f"of {metrics['docstring_coverage']['units_checked']} "
            f"({metrics['docstring_coverage']['rate']})",
            f"- Python units that are indented *and* prefixed with import context: "
            f"{metrics['context_prefixed_indented_python_units']} "
            f"({metrics['context_prefixed_indented_python_rate']})",
            "",
            "## EOS and boundary policy",
            "",
            "Every training record is one complete syntactic unit (function, "
            "method, class, arrow function, constructor or accessor). The "
            "tokenizer adds exactly one `<eos>` after the unit's final newline; "
            "no fixed-size chunking or mid-statement truncation is used. Units "
            "longer than 256 tokens are stored in `oversize.jsonl` and are not "
            "trained on in this controlled 256-context experiment.",
            "",
            "## Failures",
            "",
            "```json",
            json.dumps(report["failures"], indent=2)[:6000],
            "```",
            "",
        ]
    )
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
