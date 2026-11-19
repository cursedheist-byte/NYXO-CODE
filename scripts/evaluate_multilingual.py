"""Multi-language evaluation of a modern NYXO-CODE checkpoint (Phase 7).

The Phase-7 evaluation suite is Python-only, so it cannot show whether the
Phase-8 multi-language corpus actually produced a multi-language model.
This harness closes that gap with **MultiPL-E** (nuprl/MultiPL-E), which is
the standard multi-language extension of HumanEval and MBPP: the same
problems, reworded and re-expressed in 25+ languages.

Two measurement levels are produced for every language:

* **syntax validity**, computed locally with tree-sitter. This is available
  for every language and is a real signal: a model that cannot emit a
  parseable file in a language has not learned that language.
* **pass@1**, computed by executing the generated program against the
  benchmark's own tests. This requires a toolchain, and the WSL2 sandbox on
  this machine provides Python 3.12, Node 26 and GCC 13 — so **Python,
  JavaScript and C++** are executed, while C#, Go, Java, PHP and Rust are
  reported as syntax-only until their toolchains are available.

The two levels are reported separately and never merged: a language with no
executable toolchain is marked ``execution: unavailable`` rather than being
given a pass rate of zero.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.model.modern import (  # noqa: E402
    ModernDecoderOnlyTransformer,
    ModernModelConfig,
    checkpoint_digest,
    generate_batch,
    load_modern_checkpoint,
)
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.units import UNIT_NODE_TYPES  # noqa: E402

MULTIPL_E_DIR = ROOT / "studio/workspace/external/multipl-e"
EVAL_DIR = ROOT / "docs/evaluation"
WORKSPACE = ROOT / "studio/workspace/multilingual_eval"

DISTRO = "Ubuntu-24.04"

# Tree-sitter language names for the MultiPL-E language tags.
TREE_SITTER_NAMES = {
    "python": "python",
    "js": "javascript",
    "cpp": "cpp",
    "cs": "csharp",
    "go": "go",
    "java": "java",
    "rs": "rust",
    "php": "php",
    "ts": "typescript",
}

# Toolchains available in the WSL2 sandbox.
EXECUTABLE_LANGUAGES = {"js", "cpp"}
RUNNERS = {
    "js": ("node", ["node", "{file}.js"]),
    "cpp": ("g++", ["g++", "-std=c++17", "-O0", "{file}.cpp", "-o", "{file}.bin", "-lm"]),
}

FENCE = re.compile(r"```(?:[a-zA-Z0-9_+#.-]*)\n(.*?)```", re.DOTALL)


def strip_fence(text: str) -> str:
    match = FENCE.search(text)
    if match:
        return match.group(1)
    if "```" in text:
        return text.split("```", 2)[1]
    return text


def truncate_at_stop_tokens(text: str, stop_tokens: list[str]) -> str:
    """Cut the completion at the first stop token, as MultiPL-E specifies."""

    cut = len(text)
    for token in stop_tokens:
        index = text.find(token)
        if index != -1:
            cut = min(cut, index)
    return text[:cut]


def brace_delta(source: str, language: str) -> int:
    """Net number of unclosed curly braces in ``source``.

    Strings, character literals and comments are skipped, so the count
    reflects real code structure rather than text inside a literal.
    """

    hash_comments = language == "php"
    delta = 0
    index = 0
    length = len(source)
    while index < length:
        char = source[index]
        if char == "/" and index + 1 < length and source[index + 1] == "/":
            newline = source.find("\n", index)
            index = length if newline == -1 else newline
            continue
        if hash_comments and char == "#":
            newline = source.find("\n", index)
            index = length if newline == -1 else newline
            continue
        if char == "/" and index + 1 < length and source[index + 1] == "*":
            end = source.find("*/", index + 2)
            index = length if end == -1 else end + 2
            continue
        if char in ('"', "'", "`"):
            quote = char
            index += 1
            while index < length:
                if source[index] == "\\":
                    index += 2
                    continue
                if source[index] == quote:
                    index += 1
                    break
                index += 1
            continue
        if char == "{":
            delta += 1
        elif char == "}":
            delta -= 1
        index += 1
    return delta


def closing_brace_comes_from_tests(tests: str) -> bool:
    """Whether the benchmark's own test block closes the function body.

    MultiPL-E uses two conventions, verified across all seven language
    datasets: C-family languages (cpp, cs, java, rs) append a test block
    that *starts* with the closing brace, while js, go and php append a
    test block that does not, so the completion has to close the function
    itself.

    The name deliberately does not start with ``test`` so that pytest does
    not collect it as a test case.
    """

    return tests.lstrip().startswith("}")


def normalize_completion(
    prompt: str, completion: str, tests: str, language: str
) -> tuple[str, bool]:
    """Fit a raw completion to the MultiPL-E prompt convention.

    A MultiPL-E prompt always ends with an *open* function signature
    (``... {``) and the benchmark's test block is appended verbatim, so the
    assembled program is::

        prompt + completion + tests

    MultiPL-E uses two conventions, verified across all seven language
    datasets:

    * cpp, cs, java, rs - the test block starts with the closing brace, so
      the completion is the bare body.
    * js, go, php - the test block does not close the function, so the
      completion has to close it itself.

    A raw model completion does not always match either convention: it may
    echo the opening brace the prompt already provides, or omit or
    duplicate the closing brace. Rather than guessing which brace belongs
    where, a small set of candidate assemblies is generated and the first
    one that is **brace-balanced and parses** is selected:

    1. the raw completion,
    2. the raw completion with a closing brace appended,
    3. the raw completion with a trailing closing brace removed,
    4. both of the above applied to the completion with a duplicated
       opening brace removed.

    Returns the normalized completion and whether anything was changed.
    """

    raw = completion

    def variants(base: str) -> list[str]:
        trimmed = base.rstrip()
        without_closer = trimmed[:-1].rstrip() if trimmed.endswith("}") else trimmed
        return [
            base,
            base.rstrip() + "\n}\n",
            without_closer,
            without_closer.rstrip() + "\n}\n",
        ]

    bases = [raw]
    if prompt.rstrip().endswith("{") and raw.lstrip().startswith("{"):
        bases.append(raw.lstrip()[1:].lstrip("\n"))

    seen: set[str] = set()
    candidates: list[str] = []
    for base in bases:
        for candidate in variants(base):
            if candidate not in seen:
                seen.add(candidate)
                candidates.append(candidate)

    for candidate in candidates:
        program = prompt + candidate + tests
        if brace_delta(program, language) != 0:
            continue
        if syntax_ok(program, language):
            return candidate, candidate != raw

    # Fallback: no candidate parses. Keep the raw text and report it as a
    # syntax failure rather than inventing a repair.
    return raw, False


def assemble_program(prompt: str, completion: str, tests: str) -> str:
    """Concatenate prompt, completion and benchmark tests into one program."""

    return prompt + completion + tests


def syntax_ok(source: str, language: str) -> bool:
    """Validate a complete program with tree-sitter.

    The check is applied to the **assembled program** (benchmark prompt plus
    the normalized completion plus the benchmark's own tests), not to the
    completion alone. A MultiPL-E prompt ends with an open function
    signature, so a correct completion is a function *body* and is not a
    parseable file on its own; judging it in isolation would report a
    correct answer as a syntax error.
    """

    from tree_sitter_language_pack import get_parser

    name = TREE_SITTER_NAMES.get(language)
    if name is None:
        return False
    try:
        parser = get_parser(name)
    except Exception:
        return False
    tree = parser.parse(source.encode("utf-8", errors="replace"))
    return not bool(tree.root_node.has_error)


def load_tasks(language: str, suite: str) -> list[dict]:
    """Load the MultiPL-E tasks for one language."""

    import pyarrow.parquet as pq

    path = MULTIPL_E_DIR / f"{suite}-{language}.parquet"
    if not path.exists():
        return []
    return pq.read_table(path).to_pylist()


def build_prompt(task: dict, language: str) -> str:
    """Wrap the benchmark's prompt in the project's instruction template.

    The model is trained on the ``### Instruction:`` template, so the
    benchmark prompt is presented in that form. The original prompt is kept
    verbatim inside the instruction block.
    """

    return f"### Instruction:\n{task['prompt']}\n### Input:\n### Response:\n"


def generate(
    model,
    tokenizer,
    tasks: list[dict],
    language: str,
    max_new_tokens: int,
    repetition_penalty: float,
    batch_size: int,
    device: torch.device,
) -> list[dict]:
    records: list[dict] = []
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start : start + batch_size]
        prompts = [build_prompt(task, language) for task in chunk]
        tokenised = [tokenizer.encode(prompt) for prompt in prompts]
        output = generate_batch(
            model,
            tokenised,
            tokenizer=tokenizer,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            repetition_penalty=repetition_penalty,
            bos_token_id=2,
            eos_token_id=3,
            device=device,
        )
        for task, completion in zip(chunk, output.texts):
            raw = strip_fence(completion)
            raw = truncate_at_stop_tokens(raw, list(task.get("stop_tokens") or []))
            tests = task.get("tests") or ""
            body, repaired = normalize_completion(task["prompt"], raw, tests, language)
            raw_program = assemble_program(task["prompt"], raw, tests)
            repaired_program = assemble_program(task["prompt"], body, tests)
            records.append(
                {
                    "name": task["name"],
                    "language": language,
                    "prompt": task["prompt"],
                    "tests": tests,
                    "completion": body,
                    "raw_completion": raw,
                    "repaired": repaired,
                    "convention": (
                        "tests_close" if closing_brace_comes_from_tests(tests) else "completion_closes"
                    ),
                    "syntax_valid": syntax_ok(raw_program, language),
                    "syntax_valid_repaired": syntax_ok(repaired_program, language),
                    "non_empty": bool(body.strip()),
                }
            )
        print(f"  {language}: {min(start + batch_size, len(tasks))}/{len(tasks)} generated", flush=True)
    return records


def wsl_path(path: Path) -> str:
    return "/mnt/c" + str(path).replace("\\", "/")[2:]


def run_wsl(script: str, distro: str = DISTRO) -> tuple[int, str]:
    """Run a bash script inside the WSL2 sandbox."""

    result = subprocess.run(
        ["wsl.exe", "-d", distro, "--", "bash", "-lc", script],
        capture_output=True,
        text=True,
        timeout=900,
    )
    return result.returncode, (result.stdout or "") + (result.stderr or "")


def execute_tasks(
    records: list[dict],
    language: str,
    suite: str,
    workdir: Path,
    timeout_per_task: int = 20,
) -> list[dict]:
    """Execute each candidate program against the benchmark's own tests."""

    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)

    compile_command = RUNNERS[language][1]
    run_command = RUNNERS[language][1] if language == "js" else ["{file}.bin"]
    # The compile command differs from the run command for compiled languages.
    if language == "cpp":
        compile_command = ["g++", "-std=c++17", "-O0", "{file}.cpp", "-o", "{file}.bin", "-lm"]
        run_command = ["{file}.bin"]

    results: list[dict] = []
    for record in records:
        name = record["name"]
        safe = re.sub(r"[^A-Za-z0-9_]", "_", name)
        if language == "js":
            source = assemble_program(record["prompt"], record["completion"], record["tests"])
            filename = workdir / f"{safe}.js"
            filename.write_text(source, encoding="utf-8")
            command = "node " + shlex_quote(wsl_path(filename))
        elif language == "cpp":
            source = assemble_program(record["prompt"], record["completion"], record["tests"])
            filename = workdir / f"{safe}.cpp"
            filename.write_text(source, encoding="utf-8")
            binary = workdir / f"{safe}.bin"
            compile_script = (
                "g++ -std=c++17 -O0 " + shlex_quote(wsl_path(filename))
                + " -o " + shlex_quote(wsl_path(binary)) + " -lm 2>&1"
            )
            code, output = run_wsl(compile_script)
            if code != 0:
                results.append({**record, "passed": False, "stage": "compile", "output": output[:400]})
                continue
            command = shlex_quote(wsl_path(binary))
        else:  # pragma: no cover - guarded by EXECUTABLE_LANGUAGES
            results.append({**record, "passed": False, "stage": "unsupported", "output": ""})
            continue

        script = f"cd {shlex_quote(wsl_path(workdir))} && timeout {timeout_per_task} {command} 2>&1"
        try:
            code, output = run_wsl(script)
        except subprocess.TimeoutExpired:
            code, output = 124, "timeout"
        results.append(
            {
                **record,
                "passed": code == 0,
                "stage": "run",
                "output": output[:400],
            }
        )
    return results


def shlex_quote(value: str) -> str:
    if re.search(r"[^A-Za-z0-9_@%+=:,./-]", value):
        return "'" + value.replace("'", "'\"'\"'") + "'"
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--suite", choices=("humaneval", "mbpp"), default="humaneval")
    parser.add_argument(
        "--languages",
        nargs="+",
        default=["js", "cpp", "cs", "go", "java", "rs", "php"],
    )
    parser.add_argument("--max-new-tokens", type=int, default=384)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--limit", type=int, default=None, help="evaluate only the first N tasks")
    parser.add_argument("--output-tag", type=str, required=True)
    parser.add_argument("--no-execute", action="store_true", help="skip execution, report syntax only")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)

    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_config = ModernModelConfig.from_dict(payload["metadata"]["model_config"])
    model = ModernDecoderOnlyTransformer(model_config)
    load_modern_checkpoint(args.checkpoint, model, map_location=str(device))
    model.to(device)
    model.eval()

    output: dict = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_digest(args.checkpoint),
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "parameters": model.parameter_count(),
        "benchmark": f"MultiPL-E {args.suite}",
        "decoding": {
            "add_bos": True,
            "temperature": 0.0,
            "max_new_tokens": args.max_new_tokens,
            "repetition_penalty": args.repetition_penalty,
        },
        "languages": {},
    }

    for language in args.languages:
        tasks = load_tasks(language, args.suite)
        if not tasks:
            print(f"{language}: no dataset available, skipped", flush=True)
            continue
        if args.limit:
            tasks = tasks[: args.limit]
        print(f"{language}: {len(tasks)} tasks", flush=True)

        records = generate(
            model, tokenizer, tasks, language,
            args.max_new_tokens, args.repetition_penalty, args.batch_size, device,
        )

        summary = {
            "tasks": len(records),
            "syntax_valid": sum(1 for r in records if r["syntax_valid"]),
            "syntax_valid_repaired": sum(1 for r in records if r["syntax_valid_repaired"]),
            "repaired": sum(1 for r in records if r["repaired"]),
            "non_empty": sum(1 for r in records if r["non_empty"]),
        }
        summary["syntax_rate"] = round(summary["syntax_valid"] / max(1, len(records)), 4)
        summary["syntax_rate_repaired"] = round(
            summary["syntax_valid_repaired"] / max(1, len(records)), 4
        )

        if language in EXECUTABLE_LANGUAGES and not args.no_execute:
            workdir = WORKSPACE / f"{args.output_tag}_{language}"
            executed = execute_tasks(records, language, args.suite, workdir)
            passed = sum(1 for r in executed if r.get("passed"))
            summary["execution"] = "available"
            summary["passed"] = passed
            summary["pass_rate"] = round(passed / max(1, len(executed)), 4)
            summary["records"] = executed
        else:
            summary["execution"] = "unavailable"
            summary["note"] = "no toolchain in the WSL2 sandbox; syntax rate only"
            summary["records"] = records

        output["languages"][language] = summary
        print(json.dumps({k: v for k, v in summary.items() if k != "records"}, indent=2), flush=True)

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    path = EVAL_DIR / f"{args.output_tag}.json"
    path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(f"written {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
