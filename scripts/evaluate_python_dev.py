"""Score a checkpoint on a functional development split.

The default is the 254-task MBPP/HumanEval split; the held-out suite adds 68
authored tasks. MBPP and authored tasks use the instruction template; HumanEval
uses raw completion mode. Generation runs on the Windows host (model only);
every generated program is executed only inside the WSL2 sandbox. No held-out
or dev task is ever trained on, and hidden tasks are reserved for the final
mastery evaluation.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
import sys

for extra in (ROOT, ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from src.model import DecoderOnlyTransformer, ModelConfig  # noqa: E402
from src.model.checkpoint import load_checkpoint  # noqa: E402
from src.model.generation import generate_ids  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from verify_short_tasks import build_workspace, run_sandbox  # noqa: E402

TOKENIZER_PATH = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
DEFAULT_DEV = ROOT / "studio/workspace/datasets/nyxo-code-python-corpus-v5/dev.jsonl"
DEFAULT_OUTPUT = ROOT / "docs/evaluation/phase7_python_dev_results.json"
FENCE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL)
ASSERT_NAME = re.compile(r"assert\s+([A-Za-z_]\w*)\s*\(")
CHECK_NAME = re.compile(r"check\(([A-Za-z_]\w*)\)")
MAX_NEW_TOKENS = 140
INSTRUCT_WRAP = (
    "### Instruction:\n"
    "Complete the Python function below.\n"
    "### Input:\n"
    "```python\n{prompt}\n```\n"
    "### Response:\n"
)


def strip_fence(text: str) -> str:
    match = FENCE.search(text)
    return match.group(1) if match else text


def syntax_ok(source: str) -> bool:
    try:
        ast.parse(source)
        return True
    except (SyntaxError, ValueError):
        return False


def expected_entry_name(tests: list[str], dataset: str) -> str | None:
    text = "\n".join(tests)
    if dataset == "mbpp":
        match = ASSERT_NAME.search(text)
        return match.group(1) if match else None
    names = [name for name in CHECK_NAME.findall(text) if name != "candidate"]
    return names[-1] if names else None


def alias_solution(
    solution: str, tests: list[str], dataset: str
) -> tuple[str, str, str] | None:
    """Bind a single generated function to the name the tests call.

    MBPP prompts do not include the required function name, so strict scoring
    fails with NameError whenever the model picks a different name. The same
    applies when a HumanEval prompt is wrapped in the instruction template.
    Returns (expected_name, defined_name, aliased_solution) only when the
    solution parses and defines exactly one top-level function under another
    name; otherwise None so the strict result stands.
    """
    expected = expected_entry_name(tests, dataset)
    if not expected:
        return None
    try:
        tree = ast.parse(solution)
    except (SyntaxError, ValueError):
        return None
    defined = [node.name for node in tree.body if isinstance(node, ast.FunctionDef)]
    if expected in defined or len(defined) != 1:
        return None
    aliased = solution.rstrip() + f"\n\n{expected} = {defined[0]}\n"
    return expected, defined[0], aliased


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--dev", type=Path, default=DEFAULT_DEV)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workspace", type=Path, default=ROOT / "studio/workspace/dev_sandbox")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--distro", default="Ubuntu-24.04")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--dataset",
        choices=("mbpp", "human-eval", "authored"),
        default=None,
        help="score only one dataset (default: every task in the dev file)",
    )
    parser.add_argument(
        "--visibility",
        choices=("visible", "hidden", "all"),
        default="all",
        help="hidden tasks are reserved for the final mastery evaluation",
    )
    parser.add_argument(
        "--humaneval-prompt",
        choices=("canonical", "instruct"),
        default="canonical",
        help="canonical: raw code completion; instruct: wrap the code in the trained response template",
    )
    args = parser.parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER_PATH)
    device = torch.device(args.device)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(payload["metadata"]["model_config"])
    model = DecoderOnlyTransformer(config)
    load_checkpoint(args.checkpoint, model, tokenizer)
    model.to(device).eval()
    bos = tokenizer.special_token_id("<bos>")
    eos = tokenizer.special_token_id("<eos>")

    tasks = [json.loads(line) for line in args.dev.read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.dataset:
        tasks = [task for task in tasks if task["dataset"] == args.dataset]
    if args.visibility != "all":
        tasks = [task for task in tasks if task.get("visibility") == args.visibility]
    if args.limit:
        tasks = tasks[: args.limit]

    records = []
    sandbox_tasks = []
    alias_plan = []
    started = time.perf_counter()
    for task in tasks:
        instruct = task["dataset"] == "human-eval" and args.humaneval_prompt == "instruct"
        prompt_text = INSTRUCT_WRAP.format(prompt=task["prompt"].rstrip()) if instruct else task["prompt"]
        if task["dataset"] == "human-eval" and not instruct:
            # The tokenizer merges a prompt-final newline with the first
            # continuation token during training, so a standalone trailing
            # newline is the model's end-of-record marker. Strip it before
            # encoding; the newline is whitespace and does not change the task.
            # Instruction-template prompts (MBPP) must keep their final newline:
            # that token is part of the trained `### Response:\n` boundary.
            prompt_text = prompt_text.rstrip("\n")
        prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        prompt_ids = [bos, *prompt_ids]
        if len(prompt_ids) > config.max_sequence_length - 8:
            prompt_ids = prompt_ids[-(config.max_sequence_length - 8):]
        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        budget = min(MAX_NEW_TOKENS, config.max_sequence_length - len(prompt_ids) - 1)
        generated = generate_ids(
            model,
            input_ids,
            max_new_tokens=budget,
            eos_token_id=eos,
            temperature=0.0,
            repetition_penalty=args.repetition_penalty,
        )
        raw_ids = generated[0, len(prompt_ids):].tolist()
        new_ids = raw_ids[: raw_ids.index(eos)] if eos in raw_ids else raw_ids
        completion = tokenizer.decode(new_ids)
        code = strip_fence(completion)
        if task["dataset"] == "human-eval":
            solution = code if instruct else prompt_text + completion
        else:
            solution = code
        aliasable = task["dataset"] == "mbpp" or instruct
        alias = alias_solution(solution, task["tests"], task["dataset"]) if aliasable else None
        record = {
            "sample_id": task["sample_id"],
            "dataset": task["dataset"],
            "source_id": task["source_id"],
            "completion_tokens": len(new_ids),
            "non_empty": bool(completion.strip()),
            "syntax_valid": syntax_ok(solution),
            "completion": completion,
        }
        if alias:
            expected, defined, aliased = alias
            record["alias_expected_name"] = expected
            record["alias_defined_name"] = defined
            alias_plan.append(
                (
                    len(records),
                    {
                        "task_id": task["sample_id"].replace(":", "_") + "_alias",
                        "solution": aliased,
                        "prelude": task["prelude"],
                        "tests": task["tests"],
                    },
                )
            )
        records.append(record)
        sandbox_tasks.append(
            {
                "task_id": task["sample_id"].replace(":", "_"),
                "solution": solution,
                "prelude": task["prelude"],
                "tests": task["tests"],
            }
        )

    build_workspace(args.workspace, sandbox_tasks)
    results = run_sandbox(args.workspace, args.distro)
    for record, task in zip(records, sandbox_tasks):
        outcome = results.get(task["task_id"]) or {"passed": False, "stage": "missing", "error": "no result"}
        record["passed"] = bool(outcome.get("passed"))
        record["stage"] = outcome.get("stage")
        record["error"] = outcome.get("error")

    alias_results = {}
    if alias_plan:
        alias_workspace = args.workspace.with_name(args.workspace.name + "_alias")
        build_workspace(alias_workspace, [task for _, task in alias_plan])
        raw_alias = run_sandbox(alias_workspace, args.distro)
        for index, task in alias_plan:
            outcome = raw_alias.get(task["task_id"]) or {"passed": False, "stage": "missing", "error": "no result"}
            alias_results[index] = bool(outcome.get("passed"))
            records[index]["alias_pass"] = bool(outcome.get("passed"))
    for index, record in enumerate(records):
        record["passed_name_agnostic"] = record["passed"] or alias_results.get(index, False)

    by_dataset: dict[str, list[bool]] = {}
    by_dataset_agnostic: dict[str, list[bool]] = {}
    for record in records:
        by_dataset.setdefault(record["dataset"], []).append(record["passed"])
        by_dataset_agnostic.setdefault(record["dataset"], []).append(record["passed_name_agnostic"])
    summary = {
        name: {
            "tasks": len(values),
            "passed": sum(values),
            "rate": round(sum(values) / len(values), 4),
        }
        for name, values in sorted(by_dataset.items())
    }
    summary_agnostic = {
        name: {
            "tasks": len(values),
            "passed": sum(values),
            "rate": round(sum(values) / len(values), 4),
        }
        for name, values in sorted(by_dataset_agnostic.items())
    }
    stages: dict[str, int] = {}
    for record in records:
        if not record["passed"]:
            stages[record["stage"] or "unknown"] = stages.get(record["stage"] or "unknown", 0) + 1
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": __import__("hashlib").sha256(args.checkpoint.read_bytes()).hexdigest(),
        "dev_file": str(args.dev),
        "humaneval_prompt": args.humaneval_prompt,
        "dataset_filter": args.dataset,
        "visibility_filter": args.visibility,
        "decoding": {"add_bos": True, "repetition_penalty": args.repetition_penalty, "temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS},
        "task_count": len(records),
        "summary": summary,
        "summary_name_agnostic": summary_agnostic,
        "overall": {
            "tasks": len(records),
            "passed": sum(r["passed"] for r in records),
            "rate": round(sum(r["passed"] for r in records) / len(records), 4),
        },
        "overall_name_agnostic": {
            "tasks": len(records),
            "passed": sum(r["passed_name_agnostic"] for r in records),
            "rate": round(sum(r["passed_name_agnostic"] for r in records) / len(records), 4),
        },
        "alias": {
            "candidates": len(alias_plan),
            "passed": sum(alias_results.values()),
            "note": "MBPP prompts omit the required function name; alias binds a single generated function to the tested name",
        },
        "non_empty_rate": round(sum(r["non_empty"] for r in records) / len(records), 4),
        "syntax_rate": round(sum(r["syntax_valid"] for r in records) / len(records), 4),
        "failure_stages": stages,
        "duration_seconds": round(time.perf_counter() - started, 1),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "dev_eval", "summary": summary, "overall": report["overall"], "name_agnostic": report["overall_name_agnostic"], "alias": report["alias"], "syntax": report["syntax_rate"], "output": str(args.output)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
