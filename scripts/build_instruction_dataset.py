"""Build a provenance-tracked instruction dataset from the frozen train split.

Every example is derived only from `nyxo-code-coding-corpus-v2` train-split
samples. Responses taken from repository docstrings/comments are marked
`source_derived`; injected bug fixes are marked `synthetic_bug`. The held-out
test split is never read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.manifest import file_sha256  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402
from src.model import tokenizer_artifact_id  # noqa: E402

DATASET_ID = "9510e2bbd569455f800192021b8b498e"
DATASET_DIR = ROOT / "studio/workspace/datasets" / DATASET_ID
PROCESSED_PATH = DATASET_DIR / "deduplicated.jsonl"
SPLIT_PATH = DATASET_DIR / "split_assignment.json"
DEFAULT_OUTPUT = ROOT / "studio/workspace/datasets/nyxo-code-instruct-v1"
TOKENIZER_PATH = ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1"
MAX_SEQUENCE_TOKENS = 252  # context 256, leaving room for BOS/EOS
SEED = 20261105

LANGUAGE_LABELS = {"python": "Python", "javascript": "JavaScript", "typescript": "TypeScript"}
SUPPORTED = frozenset(LANGUAGE_LABELS)

SECRET_PATTERNS = (
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)(api[_-]?key|secret|password|passwd|access[_-]?token)\s*[:=]\s*['\"][^'\"]{8,}['\"]"),
    re.compile(r"(?i)ghp_[0-9A-Za-z]{30,}"),
)

# Docstrings and comments frequently carry license headers, generated markers or
# documentation-site boilerplate instead of describing the code. Those make
# misleading "explain this function" answers, so v2 filters them out.
BOILERPLATE_LINE = re.compile(
    r"(?i)^[\s#/*!<>%@-]*("
    r"copyright\b|\(c\)\s*\d{4}|spdx-license-identifier|licensed under\b|"
    r"this (?:file|source code|program) is (?:part of|free software|licensed)|"
    r"all rights reserved|permission is hereby granted|the above copyright notice|"
    r"(?:mit|apache|bsd|gpl|mozilla public)\s+licen[sc]e|"
    r"without warranty of any kind|distributed under the terms|see the licen[sc]e|"
    r"@license\b|@author\b|mdn reference\b|@validate\b|////\s*\["
    r")"
)

KIND_SHARES = {"completion": 0.42, "debugging": 0.31, "explanation": 0.27}

PY_DEF = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?P<kind>def|class)\s+(?P<name>[A-Za-z_]\w*)\s*(?:\(|:)"
)
JS_DECL = re.compile(
    r"(?m)^(?P<indent>[ \t]*)(?:export\s+)?(?:async\s+)?(?:function\s+(?P<fn>[A-Za-z_$][\w$]*)\s*\(|"
    r"const\s+(?P<const>[A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?\(|class\s+(?P<cls>[A-Za-z_$][\w$]*))"
)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _looks_secret(text: str) -> bool:
    return any(pattern.search(text) for pattern in SECRET_PATTERNS)


def _clean_docstring(raw: str) -> str:
    lines = [line.strip() for line in raw.strip().splitlines()]
    kept: list[str] = []
    for line in lines:
        if not line:
            if kept and kept[-1] != "":
                kept.append("")
            continue
        if BOILERPLATE_LINE.match(line):
            continue
        kept.append(line)
    text = "\n".join(kept).strip()
    if len(text) > 600:
        text = text[:600].rsplit("\n", 1)[0].rstrip() + " ..."
    return text


def _noisy_response_reason(kind: str, response: str) -> str | None:
    """Reject responses that describe licensing/generated markers, not code."""

    lines = [line.strip() for line in response.splitlines() if line.strip()]
    if not lines:
        return "empty_response"
    boilerplate = sum(1 for line in lines if BOILERPLATE_LINE.match(line))
    if kind == "explanation":
        if boilerplate:
            return "boilerplate_explanation"
        words = re.findall(r"[A-Za-z][A-Za-z_'-]+", response)
        if len(words) < 5:
            return "thin_explanation"
        url_lines = sum(1 for line in lines if "http://" in line or "https://" in line)
        if url_lines * 2 > len(lines):
            return "link_list_explanation"
    elif boilerplate:
        return "boilerplate_response"
    return None


def _clean_js_comment(raw: str) -> str:
    body = raw.strip()
    body = re.sub(r"^/\*+", "", body)
    body = re.sub(r"\*+/$", "", body)
    lines = []
    for line in body.splitlines():
        line = re.sub(r"^\s*/?\*+\s?", "", line).strip()
        if line and not BOILERPLATE_LINE.match(line):
            lines.append(line)
    text = "\n".join(lines).strip()
    if len(text) > 600:
        text = text[:600].rsplit("\n", 1)[0].rstrip() + " ..."
    return text


def _python_doc_pairs(text: str) -> Iterable[tuple[str, str, str]]:
    """Yield (kind, name, code_excerpt, docstring) for parseable-looking definitions."""

    lines = text.splitlines()
    for match in PY_DEF.finditer(text):
        kind = match.group("kind")
        name = match.group("name")
        start = text[: match.start()].count("\n")
        quote: str | None = None
        quote_line: int | None = None
        for index in range(start + 1, min(start + 13, len(lines))):
            stripped = lines[index].lstrip()
            if '"""' in stripped or "'''" in stripped:
                quote = '"""' if '"""' in stripped else "'''"
                quote_line = index
                break
            if stripped and not stripped.startswith(("@", "#")) and ":" not in stripped:
                break
        if quote is None or quote_line is None:
            continue
        doc_lines: list[str] = []
        remainder = lines[quote_line].split(quote, 1)[1]
        if quote in remainder:
            doc_lines.append(remainder.split(quote, 1)[0])
            end_line = quote_line
        else:
            doc_lines.append(remainder)
            end_line = quote_line + 1
            while end_line < min(len(lines), quote_line + 26):
                if quote in lines[end_line]:
                    doc_lines.append(lines[end_line].split(quote, 1)[0])
                    break
                doc_lines.append(lines[end_line])
                end_line += 1
            else:
                continue
        doc = _clean_docstring("\n".join(doc_lines))
        if len(doc) < 20:
            continue
        code_end = min(len(lines), max(end_line + 3, start + 4))
        code = "\n".join(lines[start:code_end]).strip()
        if len(code) < 20:
            continue
        yield kind, name, code, doc


def _js_doc_pairs(text: str) -> Iterable[tuple[str, str, str]]:
    """Yield (kind, name, code_excerpt, comment) for JSDoc/line-comment pairs."""

    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        comment_lines: list[str] = []
        start = index
        if "/**" in line:
            comment_lines.append(line)
            while "*/" not in comment_lines[-1] and index + 1 < len(lines):
                index += 1
                comment_lines.append(lines[index])
        elif line.strip().startswith("//") and len(line.strip()) >= 22:
            while index < len(lines) and lines[index].strip().startswith("//"):
                comment_lines.append(lines[index])
                index += 1
        else:
            index += 1
            continue
        comment = _clean_js_comment("\n".join(comment_lines))
        if len(comment) < 20:
            index += 1
            continue
        declaration_index = None
        for probe in range(index + 1, min(index + 4, len(lines))):
            if JS_DECL.search(lines[probe]):
                declaration_index = probe
                break
        if declaration_index is None:
            index += 1
            continue
        declaration = JS_DECL.search(lines[declaration_index])
        assert declaration is not None
        kind = "class" if declaration.group("cls") else "function"
        name = declaration.group("fn") or declaration.group("const") or declaration.group("cls") or "unknown"
        code_end = min(len(lines), declaration_index + 12)
        code = "\n".join(lines[declaration_index:code_end]).strip()
        if len(code) < 20:
            index += 1
            continue
        yield kind, name, code, comment
        index = max(index, code_end)


def _completion_examples(
    text: str,
    language: str,
    source: dict[str, Any],
    rng: random.Random,
    tokenizer: NyxoTokenizer,
) -> Iterable[dict[str, Any]]:
    lines = text.splitlines()
    candidates: list[int] = []
    for index in range(2, len(lines) - 1):
        prefix = "\n".join(lines[:index]).rstrip()
        response = lines[index].strip()
        if len(prefix) < 80 or len(response) < 8:
            continue
        if sum(character.isalnum() for character in response) < 5:
            continue
        if response.startswith(("```", "---", "===")):
            continue
        candidates.append(index)
    if not candidates:
        return
    rng.shuffle(candidates)
    for index in candidates[:1]:
        prefix = "\n".join(lines[:index]).rstrip()
        response = lines[index].strip()
        instruction = rng.choice(
            [
                f"Complete the following {LANGUAGE_LABELS[language]} code. Return only the next line.",
                f"Continue this {LANGUAGE_LABELS[language]} code with the next line.",
                f"Is {LANGUAGE_LABELS[language]} code ko complete karo. Sirf next line return karo.",
            ]
        )
        example = _make_example(
            "completion",
            instruction,
            prefix,
            response,
            language,
            source,
            response_origin="source_derived",
            transform="line_boundary_completion",
            tokenizer=tokenizer,
        )
        if example is not None:
            yield example


def _explanation_examples(
    text: str,
    language: str,
    source: dict[str, Any],
    rng: random.Random,
    tokenizer: NyxoTokenizer,
) -> Iterable[dict[str, Any]]:
    pairs = (
        list(_python_doc_pairs(text))
        if language == "python"
        else list(_js_doc_pairs(text))
    )
    if not pairs:
        return
    rng.shuffle(pairs)
    for kind, name, code, doc in pairs[:2]:
        label = "function" if kind == "def" else kind
        instructions = [
            f"Explain what this {LANGUAGE_LABELS[language]} {label} does.",
            f"Is {LANGUAGE_LABELS[language]} {label} ka kaam samjhao.",
        ]
        for instruction in instructions:
            example = _make_example(
                "explanation",
                instruction,
                code,
                doc,
                language,
                source,
                response_origin="source_derived",
                transform="docstring_or_comment",
                tokenizer=tokenizer,
            )
            if example is not None:
                yield example


def _inject_bug(line: str) -> tuple[str, str] | None:
    replacements = (
        ("==", "="),
        ("!=", "=="),
        ("<=", "<"),
        (">=", ">"),
        ("+=", "-="),
        ("-=", "+="),
        (" and ", " or "),
        (" or ", " and "),
        ("True", "False"),
        ("False", "True"),
        ("&&", "||"),
        ("||", "&&"),
    )
    if any(marker in line for marker in ("#", "//", "/*", "*/")):
        return None
    for old, new in replacements:
        if old in line:
            return line.replace(old, new, 1), old
    return None


def _debug_examples(
    text: str,
    language: str,
    source: dict[str, Any],
    rng: random.Random,
    tokenizer: NyxoTokenizer,
) -> Iterable[dict[str, Any]]:
    lines = text.splitlines()
    indices = [
        index
        for index, line in enumerate(lines)
        if 8 <= len(line.strip()) <= 120 and _inject_bug(line) is not None
    ]
    if not indices:
        return
    rng.shuffle(indices)
    for index in indices[:2]:
        injected = _inject_bug(lines[index])
        if injected is None:
            continue
        buggy_line, replaced = injected
        buggy_lines = list(lines)
        buggy_lines[index] = buggy_line
        start = max(0, index - 7)
        end = min(len(lines), index + 5)
        buggy_code = "\n".join(buggy_lines[start:end]).strip()
        response = lines[index].strip()
        instruction = rng.choice(
            [
                f"Fix the bug in this {LANGUAGE_LABELS[language]} code. Return only the corrected line.",
                f"This {LANGUAGE_LABELS[language]} code has a bug. Return the fixed line.",
                f"Is {LANGUAGE_LABELS[language]} code me bug hai. Sirf sahi line return karo.",
            ]
        )
        example = _make_example(
            "debugging",
            instruction,
            buggy_code,
            response,
            language,
            source,
            response_origin="synthetic_bug",
            transform=f"operator_injection:{replaced}",
            tokenizer=tokenizer,
        )
        if example is not None:
            yield example


def _make_example(
    kind: str,
    instruction: str,
    input_code: str,
    response: str,
    language: str,
    source: dict[str, Any],
    *,
    response_origin: str,
    transform: str,
    tokenizer: NyxoTokenizer,
) -> dict[str, Any] | None:
    def build(code: str) -> str:
        prompt = (
            "### Instruction:\n"
            f"{instruction}\n"
            "### Input:\n"
            f"```{language}\n"
            f"{code.rstrip()}\n"
            "```\n"
            "### Response:\n"
        )
        return prompt + response.strip() + "\n"

    code_lines = input_code.rstrip().splitlines()
    text = build(input_code)
    while len(tokenizer.encode(text, add_special_tokens=True)) > MAX_SEQUENCE_TOKENS and len(code_lines) > 4:
        code_lines = code_lines[1:]
        text = build("\n".join(code_lines))
    if len(tokenizer.encode(text, add_special_tokens=True)) > MAX_SEQUENCE_TOKENS:
        return None
    prompt = (
        "### Instruction:\n"
        f"{instruction}\n"
        "### Input:\n"
        f"```{language}\n"
        f"{chr(10).join(code_lines)}\n"
        "```\n"
        "### Response:\n"
    )
    return {
        "example_id": f"{kind}-{source['sample_id']}-{_sha256(prompt + response)[:12]}",
        "kind": kind,
        "instruction": instruction,
        "prompt": prompt,
        "response": response.strip(),
        "text": text,
        "language": language,
        "source": source,
        "response_origin": response_origin,
        "transform": transform,
        "synthetic": response_origin.startswith("synthetic"),
    }


def _validate(record: dict[str, Any], tokenizer: NyxoTokenizer) -> str | None:
    if not record["response"].strip():
        return "empty_response"
    if len(record["response"]) < 8:
        return "short_response"
    if _looks_secret(record["text"]):
        return "secret_pattern"
    tokens = tokenizer.encode(record["text"], add_special_tokens=True)
    if len(tokens) > MAX_SEQUENCE_TOKENS:
        return "sequence_too_long"
    if len(tokens) < 12:
        return "sequence_too_short"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--processed", type=Path, default=PROCESSED_PATH)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--tokenizer", type=Path, default=TOKENIZER_PATH)
    parser.add_argument("--max-examples", type=int, default=8000)
    parser.add_argument("--validation-sources", type=int, default=2)
    parser.add_argument(
        "--filter-noise",
        action="store_true",
        help="drop license/generated/link-list responses that do not describe code",
    )
    parser.add_argument(
        "--stratify-kinds",
        action="store_true",
        help="sample by KIND_SHARES instead of preserving the raw generator mix",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    assignment = SplitAssignment.load(args.split)
    assignment.validate()
    train_samples = {
        sample_id for sample_id, split in assignment.sample_to_split.items() if split == "train"
    }
    if not train_samples:
        raise ValueError("No train samples in the split assignment")

    rng = random.Random(SEED)
    rejects: Counter[str] = Counter()
    examples_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_hashes: set[str] = set()
    train_sources: set[str] = set()
    records_seen = 0
    per_source_cap = max(80, (args.max_examples * 3) // 24)

    with args.processed.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            sample = json.loads(line)
            sample_id = sample["sample_id"]
            if sample_id not in train_samples:
                continue
            metadata = sample["metadata"]
            language = metadata.get("programming_language")
            if language not in SUPPORTED:
                continue
            if metadata.get("content_type") not in {"source", "test"}:
                continue
            source_id = sample["source_id"]
            if len(examples_by_source[source_id]) >= per_source_cap:
                continue
            text = sample["text"]
            if len(text) < 40 or _looks_secret(text):
                continue
            records_seen += 1
            train_sources.add(source_id)
            source = {
                "sample_id": sample_id,
                "source_id": source_id,
                "repository_url": metadata.get("repository_url"),
                "source_url": metadata.get("source_url"),
                "path": metadata.get("path"),
                "license_spdx": metadata.get("license_spdx"),
                "license_name": metadata.get("license_name"),
                "commit": metadata.get("commit"),
                "content_sha256": sample["content_sha256"],
                "split": "train",
            }
            generators = (
                _explanation_examples(text, language, source, rng, tokenizer),
                _debug_examples(text, language, source, rng, tokenizer),
                _completion_examples(text, language, source, rng, tokenizer),
            )
            for generator in generators:
                for record in generator:
                    if len(examples_by_source[source_id]) >= per_source_cap:
                        break
                    if args.filter_noise:
                        noise = _noisy_response_reason(record["kind"], record["response"])
                        if noise is not None:
                            rejects[noise] += 1
                            continue
                    reason = _validate(record, tokenizer)
                    if reason is not None:
                        rejects[reason] += 1
                        continue
                    digest = _sha256(record["prompt"] + "\x00" + record["response"])
                    if digest in seen_hashes:
                        rejects["duplicate_example"] += 1
                        continue
                    seen_hashes.add(digest)
                    record["prompt_sha256"] = _sha256(record["prompt"])
                    record["example_sha256"] = digest
                    examples_by_source[source_id].append(record)

    examples: list[dict[str, Any]] = []
    if args.stratify_kinds:
        by_kind: dict[str, dict[str, list[dict[str, Any]]]] = {
            kind: {} for kind in KIND_SHARES
        }
        for source_id, rows in examples_by_source.items():
            rng.shuffle(rows)
            for record in rows:
                if record["kind"] in by_kind:
                    by_kind[record["kind"]].setdefault(source_id, []).append(record)
        for kind in KIND_SHARES:
            if not by_kind[kind]:
                raise ValueError(f"Stratified build requested but kind {kind!r} produced no examples")
        sources_ordered = sorted(examples_by_source)
        rng.shuffle(sources_ordered)
        for kind, share in KIND_SHARES.items():
            target = round(args.max_examples * share)
            picked = 0
            cursor = 0
            while picked < target:
                added = False
                for source_id in sources_ordered:
                    rows = by_kind[kind].get(source_id, [])
                    if cursor < len(rows):
                        examples.append(rows[cursor])
                        picked += 1
                        added = True
                        if picked >= target:
                            break
                if not added:
                    break
                cursor += 1
        rng.shuffle(examples)
    else:
        sources_ordered = sorted(examples_by_source)
        rng.shuffle(sources_ordered)
        cursor = 0
        while len(examples) < args.max_examples:
            added = False
            for source_id in sources_ordered:
                rows = examples_by_source[source_id]
                if cursor < len(rows):
                    examples.append(rows[cursor])
                    added = True
                    if len(examples) >= args.max_examples:
                        break
            if not added:
                break
            cursor += 1

    if not examples:
        raise ValueError("No instruction examples passed validation")

    sources = sorted({record["source"]["source_id"] for record in examples})
    rng.shuffle(sources)
    validation_count = min(args.validation_sources, max(0, len(sources) - 1))
    validation_sources = set(sources[:validation_count])
    train_examples = [record for record in examples if record["source"]["source_id"] not in validation_sources]
    validation_examples = [record for record in examples if record["source"]["source_id"] in validation_sources]
    if not train_examples:
        raise ValueError("Instruction train split is empty")
    if validation_count and not validation_examples:
        raise ValueError("Instruction validation split is empty")

    kind_counts = Counter(record["kind"] for record in examples)
    language_counts = Counter(record["language"] for record in examples)
    origin_counts = Counter(record["response_origin"] for record in examples)
    source_counts = Counter(record["source"]["source_id"] for record in examples)

    stats = {
        "seed": SEED,
        "processed_path": str(args.processed.relative_to(ROOT)).replace("\\", "/"),
        "processed_sha256": file_sha256(args.processed),
        "split_path": str(args.split.relative_to(ROOT)).replace("\\", "/"),
        "split_sha256": file_sha256(args.split),
        "split_id": assignment.split_id,
        "dataset_version": assignment.dataset_version,
        "tokenizer_version": tokenizer.config.version,
        "tokenizer_artifact_id": tokenizer_artifact_id(tokenizer),
        "max_sequence_tokens": MAX_SEQUENCE_TOKENS,
        "builder_options": {
            "max_examples": args.max_examples,
            "validation_sources": args.validation_sources,
            "filter_noise": bool(args.filter_noise),
            "stratify_kinds": bool(args.stratify_kinds),
            "kind_shares": dict(KIND_SHARES) if args.stratify_kinds else None,
        },
        "examples": len(examples),
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "train_sources": sorted({record["source"]["source_id"] for record in train_examples}),
        "validation_sources": sorted(validation_sources),
        "kind_counts": dict(sorted(kind_counts.items())),
        "language_counts": dict(sorted(language_counts.items())),
        "response_origin_counts": dict(sorted(origin_counts.items())),
        "source_counts": dict(sorted(source_counts.items())),
        "records_scanned": records_seen,
        "train_sources_seen": sorted(train_sources),
        "rejects": dict(sorted(rejects.items())),
        "notes": [
            "Only train-split samples are read; test and validation splits are never used.",
            "Source-derived responses come from repository docstrings or comments.",
            "synthetic_bug responses are original lines paired with an injected operator bug.",
            "Hinglish instruction variants are paired with the original English/code response, not fabricated Hindi prose.",
            "License/SPDX/generated-doc boilerplate is stripped from docstrings and rejected as a standalone response when --filter-noise is set.",
        ],
    }

    if args.dry_run:
        print(json.dumps(stats, indent=2, ensure_ascii=False))
        return 0

    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train_examples), ("validation.jsonl", validation_examples)):
        path = args.output / name
        with path.open("w", encoding="utf-8", newline="\n") as handle:
            for record in rows:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    with (args.output / "all.jsonl").open("w", encoding="utf-8", newline="\n") as handle:
        for record in examples:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    stats["files"] = {
        name: {"sha256": file_sha256(args.output / name), "bytes": (args.output / name).stat().st_size}
        for name in ("all.jsonl", "train.jsonl", "validation.jsonl")
    }
    (args.output / "manifest.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
