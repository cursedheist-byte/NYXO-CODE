"""Score the Cycle 1 checkpoint under the published baseline decoding settings.

The main Cycle 1 evaluation uses BOS + repetition penalty because the fine-tune
was trained with a leading BOS. This script re-runs only the two suites with the
historical decoding (no BOS, no penalty) so the regression comparison against
the published 25-task baseline is apples-to-apples.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import evaluate_cycle1 as E  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.manifest import DatasetManifest  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402

CHECKPOINT = E.RUN_DIR / "checkpoint_best_step_00001124.pt"
DECODING = {"add_bos_token": False, "repetition_penalty": 1.0}


def main() -> int:
    E.OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = NyxoTokenizer.from_pretrained(E.TOKENIZER_DIR)
    assignment = SplitAssignment.load(E.SPLIT_PATH)
    manifest = DatasetManifest.load(E.MANIFEST_PATH)

    instruction_tasks, instruction_info = E.build_instruction_suite(tokenizer, assignment)
    regression_tasks, _ = E.regression_suite(tokenizer, assignment, manifest)
    model = E.load_model(CHECKPOINT, tokenizer, device)

    payload = {
        "label": "cycle1_step1124_legacy_decoding",
        "checkpoint_path": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
        "checkpoint_sha256": E.sha256_file(CHECKPOINT),
        "decoding": {"temperature": 0.0, "top_k": None, "max_new_tokens": E.MAX_NEW_TOKENS, **DECODING},
        "instruction_tasks": len(instruction_tasks),
        "regression_tasks": len(regression_tasks),
    }
    for suite_name, tasks in (("instruction", instruction_tasks), ("regression", regression_tasks)):
        records = []
        for task in tasks:
            completion, elapsed, budget = E.generate_for(model, tokenizer, task, DECODING, device)
            records.append(
                {
                    "task_id": task["task_id"],
                    "kind": task["kind"],
                    "language": task["language"],
                    "prompt": task["prompt"],
                    "expected": task["expected"],
                    "max_new_tokens": budget,
                    "elapsed_seconds": elapsed,
                    **E.score(task["kind"], completion, task["expected"], task["language"], task.get("syntax_mode"), suite_name),
                }
            )
        payload[suite_name] = {"records": records, "metrics": E.summarise(records)}
        overall = payload[suite_name]["metrics"]["overall"]
        print(
            f"{suite_name}: exact {overall['exact']['rate']} | contained "
            f"{overall['expected_contained']['rate']} | contract {overall['contract_followed']['rate']} | "
            f"degenerate {overall['degenerate']['rate']} | syntax {overall['syntax']['rate']}"
        )

    output = E.OUT_DIR / f"{E.EVAL_VERSION}_cycle1_step1124_legacy.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
