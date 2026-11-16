"""Compare decoding presets for the Cycle 2 fine-tuned model.

The regression suite showed near-empty outputs under the Cycle 1 "improved"
preset (BOS + repetition penalty). This diagnostic applies identical presets to
both suites so the choice is measured rather than guessed.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import evaluate_cycle1 as E  # noqa: E402
from src.model import DecoderOnlyTransformer, ModelConfig  # noqa: E402
from src.model.checkpoint import load_checkpoint  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402
from src.training.data.manifest import DatasetManifest  # noqa: E402

CHECKPOINT = ROOT / "studio/workspace/runs/phase7-cycle2-instruct-5b7ff4bc45c0/checkpoint_best_step_00001708.pt"
TOKENIZER_DIR = ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1"
OUT_PATH = ROOT / "docs/evaluation/phase7_cycle2_decoding_diagnostic.json"

PRESETS = {
    "no_bos_rp1.0": {"add_bos_token": False, "repetition_penalty": 1.0},
    "bos_rp1.0": {"add_bos_token": True, "repetition_penalty": 1.0},
    "bos_rp1.1": {"add_bos_token": True, "repetition_penalty": 1.1},
    "no_bos_rp1.1": {"add_bos_token": False, "repetition_penalty": 1.1},
}


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = NyxoTokenizer.from_pretrained(TOKENIZER_DIR)
    assignment = SplitAssignment.load(E.SPLIT_PATH)
    manifest = DatasetManifest.load(E.MANIFEST_PATH)
    print("building suites")
    instruction_tasks, _ = E.build_instruction_suite(tokenizer, assignment)
    regression_tasks, _ = E.regression_suite(tokenizer, assignment, manifest)

    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    config = ModelConfig.from_dict(payload["metadata"]["model_config"])
    model = DecoderOnlyTransformer(config)
    load_checkpoint(CHECKPOINT, model, tokenizer)
    model.to(device)
    model.eval()

    results = {}
    for name, decoding in PRESETS.items():
        entry = {"decoding": decoding, "suites": {}}
        for suite_name, tasks in (("instruction", instruction_tasks), ("regression", regression_tasks)):
            records = []
            started = time.perf_counter()
            for task in tasks:
                completion, elapsed, budget = E.generate_for(model, tokenizer, task, decoding, device)
                records.append(
                    {
                        "task_id": task["task_id"],
                        "kind": task["kind"],
                        "language": task["language"],
                        "completion": completion,
                        "max_new_tokens": budget,
                        **E.score(
                            task["kind"],
                            completion,
                            task["expected"],
                            task["language"],
                            task.get("syntax_mode"),
                            suite_name,
                        ),
                    }
                )
            entry["suites"][suite_name] = {
                "metrics": E.summarise(records),
                "duration_seconds": round(time.perf_counter() - started, 2),
            }
            print(
                f"{name} {suite_name}: "
                f"non_empty {entry['suites'][suite_name]['metrics']['overall']['non_empty']['rate']} "
                f"contract {entry['suites'][suite_name]['metrics']['overall']['contract_followed']['rate']}"
            )
        results[name] = entry

    OUT_PATH.write_text(
        json.dumps(
            {
                "checkpoint": str(CHECKPOINT.relative_to(ROOT)).replace("\\", "/"),
                "tokenizer": tokenizer.config.version,
                "presets": results,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
