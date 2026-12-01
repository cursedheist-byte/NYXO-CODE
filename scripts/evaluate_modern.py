"""Evaluate a modern NYXO-CODE checkpoint against the frozen suites.

The evaluation protocol is deliberately identical to the Phase-7 protocol so
that a new checkpoint can be compared directly against the project best
(cycle 15: 5/39 on the frozen benchmark, 13/302 on the held-out suite):

* greedy decoding, temperature 0;
* BOS prepended to every prompt;
* repetition penalty 1.1 applied to the prompt tokens, matching the Phase-7
  generator exactly, so the comparison is like-for-like;
* ``max_new_tokens`` 140;
* the same prompt templates, taken from the task files themselves.

Two suites are supported:

* ``benchmark`` — ``docs/evaluation/phase7_python_benchmark.json``, the
  frozen 39-task suite used since cycle 1;
* ``heldout`` — ``docs/evaluation/phase7_python_heldout_v1.jsonl``, the
  302-task development split (authored + HumanEval + MBPP).

Local metrics (syntax validity, non-empty rate, immediate-EOS rate, repeated
line rate) are computed without a sandbox. Functional pass counts require
execution; the generated predictions are written in the format that
``scripts/evaluate_python_functional.py`` already consumes, so the existing
WSL2 harness is reused unchanged.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.evaluation.batching import batch_plan  # noqa: E402
from src.model.modern import (  # noqa: E402
    ModernDecoderOnlyTransformer,
    ModernModelConfig,
    checkpoint_digest,
    generate_batch,
    load_modern_checkpoint,
)
from src.tokenizer import NyxoTokenizer  # noqa: E402

BENCHMARK = ROOT / "docs/evaluation/phase7_python_benchmark.json"
HELDOUT = ROOT / "docs/evaluation/phase7_python_heldout_v1.jsonl"
HINDI_BENCHMARK = ROOT / "docs/evaluation/hindi_benchmark.json"
EVAL_DIR = ROOT / "docs/evaluation"


def strip_fence(text: str) -> str:
    """Remove a markdown code fence, mirroring the Phase-7 evaluator."""

    match = re.search(r"```(?:[a-zA-Z0-9_+#.-]*)\n(.*?)```", text, re.DOTALL)
    if match:
        return match.group(1)
    if "```" in text:
        return text.split("```", 2)[1]
    return text


def is_valid_python(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except SyntaxError:
        return False
    except Exception:
        return False


def repeated_line_rate(code: str) -> float:
    lines = [line.strip() for line in code.splitlines() if line.strip()]
    if not lines:
        return 0.0
    counts = Counter(lines)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(lines)


def load_benchmark() -> list[dict]:
    document = json.loads(BENCHMARK.read_text(encoding="utf-8"))
    return document["tasks"]


def load_heldout() -> list[dict]:
    tasks = []
    with HELDOUT.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def load_hindi() -> list[dict]:
    """The Hindi/Hinglish suite.

    The same authored task appears once per register, so the English
    tasks are the control for the Hindi and Hinglish ones.
    """

    document = json.loads(HINDI_BENCHMARK.read_text(encoding="utf-8"))
    return document["tasks"]


def gpu_contention() -> dict:
    """Record what else was on the GPU when the evaluation ran.

    This card is shared with whatever else the owner runs. Unreal Engine
    5.8 was measured taking 79 % of the card's SM time, and an evaluation
    taken while it ran is not comparable with one taken on a quiet card.
    The measurement has to say which it was.
    """

    if not torch.cuda.is_available():
        return {"available": False}
    report: dict = {"available": True}
    try:
        report["utilisation_percent"] = round(
            torch.cuda.utilization(), 1
        )
        report["memory_used_mb"] = round(
            torch.cuda.memory_allocated() / (1024 * 1024), 1
        )
    except Exception:  # pragma: no cover - diagnostics only
        pass
    try:
        import subprocess

        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-compute-apps=process_name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout
        names = {
            line.strip()
            for line in output.splitlines()
            if line.strip() and "python" not in line.lower()
        }
        report["other_gpu_processes"] = sorted(names)
    except Exception:  # pragma: no cover - diagnostics only
        report["other_gpu_processes"] = []
    return report


def run_suite(
    model,
    tokenizer,
    tasks: list[dict],
    prompt_key: str,
    id_key: str,
    max_new_tokens: int,
    repetition_penalty: float,
    batch_size: int,
    device: torch.device,
    use_cache: bool = True,
    partial_path: Path | None = None,
    resume: bool = False,
    sort_by_length: bool = False,
) -> list[dict]:
    """Generate completions for every task and attach the local metrics.

    The records are appended to ``partial_path`` after every batch, so a
    process that is killed - by a GPU driver reset, a power-off, or a
    manual stop - loses at most the batch that was in flight. With
    ``resume`` set, a later run picks the finished tasks up from that file
    instead of generating them a second time.

    That matters here because this evaluation runs on a card that is shared
    with the owner's editor and is reset by the hypervisor without warning.
    Before this change a kill lost the whole suite: three attempts in a row
    died partway through the held-out tasks and every one of them had to
    start again from the first task.
    """

    by_id: dict[str, dict] = {}
    if partial_path is not None and resume and partial_path.exists():
        with partial_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    # A batch cut in half by a kill leaves a truncated
                    # line. It is dropped and the task is generated again.
                    continue
                key = record.get("task_id")
                if key is not None:
                    by_id[key] = record
        if by_id:
            print(
                f"  resuming: {len(by_id)} of {len(tasks)} tasks already generated",
                flush=True,
            )

    pending = [task for task in tasks if task.get(id_key) not in by_id]
    tokenised = [tokenizer.encode(task[prompt_key]) for task in pending]
    for batch in batch_plan(tokenised, batch_size, sort_by_length):
        chunk = [pending[index] for index in batch]
        tokens = [tokenised[index] for index in batch]
        output = generate_batch(
            model,
            tokens,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            repetition_penalty=repetition_penalty,
            bos_token_id=2,
            eos_token_id=3,
            device=device,
            use_cache=use_cache,
        )
        batch_records = []
        for task, completion, finish in zip(chunk, output.texts, output.finish_reasons):
            code = strip_fence(completion)
            record = {
                "task_id": task[id_key],
                "sample_id": task.get("sample_id", task[id_key]),
                "completion": completion,
                "code": code,
                "syntax_valid": is_valid_python(code),
                "non_empty": bool(code.strip()),
                "immediate_eos": finish == "eos" and len(code.strip()) == 0,
                "repeated_line_rate": round(repeated_line_rate(code), 4),
                "generated_tokens": len(tokenizer.encode(code)) if code.strip() else 0,
            }
            by_id[task[id_key]] = record
            batch_records.append(record)
        if partial_path is not None and batch_records:
            with partial_path.open("a", encoding="utf-8") as handle:
                for record in batch_records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
        print(
            f"  {len(by_id)}/{len(tasks)} generated",
            flush=True,
        )
    # The records are returned in task order, so a caller can zip them
    # against the task list even when some tasks were resumed.
    return [by_id[task[id_key]] for task in tasks if task[id_key] in by_id]


def summarise(records: list[dict], suite: str) -> dict:
    total = len(records)
    syntax = sum(1 for r in records if r["syntax_valid"])
    # An empty completion parses as valid Python - ``ast.parse("")``
    # succeeds - so the syntax count alone flatters the model. The count of
    # completions that are both non-empty and syntactically valid is the
    # honest version of the same question.
    syntax_non_empty = sum(
        1 for r in records if r["syntax_valid"] and r["non_empty"]
    )
    non_empty = sum(1 for r in records if r["non_empty"])
    immediate_eos = sum(1 for r in records if r["immediate_eos"])
    repeated = sum(1 for r in records if r["repeated_line_rate"] > 0.1)
    return {
        "suite": suite,
        "tasks": total,
        "syntax_valid": syntax,
        "syntax_rate": round(syntax / total, 4) if total else 0.0,
        "syntax_valid_non_empty": syntax_non_empty,
        "syntax_rate_non_empty": (
            round(syntax_non_empty / total, 4) if total else 0.0
        ),
        "non_empty": non_empty,
        "non_empty_rate": round(non_empty / total, 4) if total else 0.0,
        "immediate_eos": immediate_eos,
        "immediate_eos_rate": round(immediate_eos / total, 4) if total else 0.0,
        "repeated_line_over_10pct": repeated,
        "repeated_line_rate_over_10pct": round(repeated / total, 4) if total else 0.0,
        "mean_generated_tokens": round(
            sum(r["generated_tokens"] for r in records) / total, 2
        ) if total else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--suite", choices=("benchmark", "heldout", "hindi", "both", "all"), default="both")
    parser.add_argument("--max-new-tokens", type=int, default=140)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help=(
            "use the uncached generator, which re-runs the whole forward pass "
            "for every decoded token; it is kept so the cached path can be "
            "cross-checked against it on a real checkpoint. This is the "
            "default, because on this hardware the cached path measured "
            "3.4x to 4.3x SLOWER (see docs/BENCHMARK_HISTORY.md 3.1a)"
        ),
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help=(
            "use the key/value-cached generator instead. The two paths "
            "produce identical token sequences (39/39 on the real "
            "step-3,250 checkpoint), so the scores are the same; only the "
            "speed differs, and on this hardware the uncached path is the "
            "faster one"
        ),
    )
    parser.add_argument(
        "--bucket-by-length",
        dest="bucket_by_length",
        action="store_true",
        help=(
            "batch the tasks within runs of equal prompt length, so that the "
            "cached generator can fill its cache. This changes the batch "
            "composition, so it is not the recorded protocol"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "reuse the tasks already generated into the per-suite partial "
            "file, so an evaluation that was killed does not start over"
        ),
    )
    parser.add_argument("--output-tag", type=str, required=True)
    parser.add_argument("--max-sequence-length", type=int, default=2048)
    args = parser.parse_args()
    if args.no_cache and args.use_cache:
        raise SystemExit("--no-cache and --use-cache cannot both be given")
    # The uncached generator is the default: on this hardware the cached
    # path measured 3.4x to 4.3x slower, because it cannot batch rows of
    # different prompt lengths. The two paths produce identical token
    # sequences, so the scores do not depend on which one is used.
    use_cache = args.use_cache and not args.no_cache

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_config = ModernModelConfig.from_dict(payload["metadata"]["model_config"])
    model = ModernDecoderOnlyTransformer(model_config)
    load_modern_checkpoint(args.checkpoint, model, map_location=str(device))
    model.to(device)
    model.eval()

    digest = checkpoint_digest(args.checkpoint)
    output: dict = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": digest,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameters": model.parameter_count(),
        "model_config": model_config.to_dict(),
        "decoding": {
            "add_bos": True,
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
            "repetition_penalty": args.repetition_penalty,
            "generator": "cached" if use_cache else "uncached",
            "batch_composition": (
                "bucketed by prompt length" if args.bucket_by_length else "file order"
            ),
        },
        "gpu_contention": gpu_contention(),
    }

    if args.suite in {"benchmark", "both", "all"}:
        tasks = load_benchmark()
        print(f"benchmark suite: {len(tasks)} tasks", flush=True)
        records = run_suite(
            model, tokenizer, tasks, "prompt", "task_id",
            args.max_new_tokens, args.repetition_penalty, args.batch_size, device,
            use_cache=use_cache,
            partial_path=EVAL_DIR / f"{args.output_tag}_benchmark_partial.jsonl",
            resume=args.resume,
            sort_by_length=args.bucket_by_length,
        )
        output["benchmark"] = summarise(records, "benchmark")
        predictions = EVAL_DIR / f"{args.output_tag}_benchmark_predictions.json"
        predictions.write_text(
            json.dumps(
                {
                    "suite": "benchmark",
                    "decoding": output["decoding"],
                    # The shape below is what
                    # ``scripts/evaluate_python_functional.py`` consumes, so
                    # the Phase-8 generations can be executed by the same
                    # sandbox that produced the Phase-7 numbers.
                    "checkpoints": [
                        {
                            "label": f"{args.output_tag}/{args.checkpoint.name}",
                            "path": str(args.checkpoint),
                            "sha256": digest,
                            "add_bos": True,
                            "repetition_penalty": args.repetition_penalty,
                            "records": records,
                        }
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        output["benchmark_predictions"] = str(predictions)
        print(json.dumps(output["benchmark"], indent=2))

    if args.suite in {"heldout", "both", "all"}:
        tasks = load_heldout()
        print(f"held-out suite: {len(tasks)} tasks", flush=True)
        records = run_suite(
            model, tokenizer, tasks, "prompt", "sample_id",
            args.max_new_tokens, args.repetition_penalty, args.batch_size, device,
            use_cache=use_cache,
            partial_path=EVAL_DIR / f"{args.output_tag}_heldout_partial.jsonl",
            resume=args.resume,
            sort_by_length=args.bucket_by_length,
        )
        output["heldout"] = summarise(records, "heldout")
        predictions = EVAL_DIR / f"{args.output_tag}_heldout_predictions.json"
        predictions.write_text(
            json.dumps(
                {
                    "suite": "heldout",
                    "decoding": output["decoding"],
                    "checkpoints": [
                        {
                            "label": f"{args.output_tag}/{args.checkpoint.name}",
                            "path": str(args.checkpoint),
                            "sha256": digest,
                            "add_bos": True,
                            "repetition_penalty": args.repetition_penalty,
                            "records": records,
                        }
                    ],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        output["heldout_predictions"] = str(predictions)
        print(json.dumps(output["heldout"], indent=2))

    if args.suite in {"hindi", "all"}:
        tasks = load_hindi()
        print(f"hindi suite: {len(tasks)} tasks", flush=True)
        records = run_suite(
            model, tokenizer, tasks, "prompt", "task_id",
            args.max_new_tokens, args.repetition_penalty, args.batch_size, device,
            use_cache=use_cache,
            partial_path=EVAL_DIR / f"{args.output_tag}_hindi_partial.jsonl",
            resume=args.resume,
            sort_by_length=args.bucket_by_length,
        )
        # The per-register summary is the point of this suite: the English
        # tasks are the control for the Hindi and Hinglish ones, so the
        # score is reported for each register separately.
        by_register: dict[str, dict[str, int]] = {}
        for task, record in zip(tasks, records):
            register = task.get("register", "unknown")
            bucket = by_register.setdefault(
                register, {"tasks": 0, "syntax_valid": 0, "non_empty": 0}
            )
            bucket["tasks"] += 1
            if record.get("syntax_valid"):
                bucket["syntax_valid"] += 1
            if record.get("non_empty"):
                bucket["non_empty"] += 1
        output["hindi"] = {
            **summarise(records, "hindi"),
            "suite": "hindi_hinglish_v1",
            "by_register": by_register,
        }
        predictions = EVAL_DIR / f"{args.output_tag}_hindi_predictions.json"
        predictions.write_text(
            json.dumps(
                {
                    "suite": "hindi",
                    "decoding": output["decoding"],
                    "checkpoints": [
                        {
                            "label": f"{args.output_tag}/{args.checkpoint.name}",
                            "path": str(args.checkpoint),
                            "sha256": digest,
                            "add_bos": True,
                            "repetition_penalty": args.repetition_penalty,
                            "records": records,
                        }
                    ],
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        output["hindi_predictions"] = str(predictions)
        print(json.dumps(output["hindi"], indent=2, ensure_ascii=False))

    path = EVAL_DIR / f"{args.output_tag}.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"written {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
