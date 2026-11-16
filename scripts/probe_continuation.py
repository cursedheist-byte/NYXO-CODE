"""Probe raw continuation (published 25-task regression suite) for checkpoint(s).

Uses the fixed continuation preset: no BOS, no repetition penalty. No generated
code is executed; this only measures non-empty output, contract compliance and
delimiter balance.
"""

from __future__ import annotations

import argparse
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
from src.training.data.manifest import DatasetManifest  # noqa: E402
from src.training.data.splitting import SplitAssignment  # noqa: E402

DECODING = {"add_bos_token": False, "repetition_penalty": 1.0}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", required=True)
    parser.add_argument("--tokenizer", type=Path, default=ROOT / "configs/tokenizer/phase7_byte_level_bpe_8k_v1")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer)
    assignment = SplitAssignment.load(E.SPLIT_PATH)
    manifest = DatasetManifest.load(E.MANIFEST_PATH)
    tasks, _ = E.regression_suite(tokenizer, assignment, manifest)
    print(f"regression tasks: {len(tasks)}", flush=True)

    results = []
    for spec in args.checkpoint:
        label, _, raw_path = spec.partition("=")
        path = Path(raw_path or label)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        config = ModelConfig.from_dict(payload["metadata"]["model_config"])
        model = DecoderOnlyTransformer(config)
        load_checkpoint(path, model, tokenizer)
        model.to(device)
        model.eval()
        records = []
        started = time.perf_counter()
        for task in tasks:
            completion, _, _ = E.generate_for(model, tokenizer, task, DECODING, device)
            records.append(
                {
                    "task_id": task["task_id"],
                    "kind": task["kind"],
                    "language": task["language"],
                    "completion": completion,
                    **E.score(task["kind"], completion, task["expected"], task["language"], task.get("syntax_mode"), "regression"),
                }
            )
        metrics = E.summarise(records)["overall"]
        entry = {
            "label": label,
            "path": str(path.relative_to(ROOT)).replace("\\", "/") if path.is_relative_to(ROOT) else str(path),
            "sha256": E.sha256_file(path),
            "metrics": metrics,
            "duration_seconds": round(time.perf_counter() - started, 2),
        }
        results.append(entry)
        print(
            f"{label}: non_empty {metrics['non_empty']['rate']} | "
            f"substantive {metrics['substantive']['rate']} | "
            f"contract {metrics['contract_followed']['rate']} | "
            f"delim {metrics['delimiter_balance']['rate']}",
            flush=True,
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if args.output:
        args.output.write_text(
            json.dumps(
                {"decoding": DECODING, "checkpoints": results},
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
