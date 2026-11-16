"""Generate text from a saved NYXO-CODE checkpoint."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import (  # noqa: E402
    DecoderOnlyTransformer,
    ModelConfig,
    generate_text,
    load_checkpoint,
    tokenizer_artifact_id,
)
from src.tokenizer import NyxoTokenizer  # noqa: E402

TOKENIZER_SEARCH_ROOT = ROOT / "configs/tokenizer"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/phase3_reference_model.pt")
    parser.add_argument(
        "--tokenizer-artifact",
        type=Path,
        default=None,
        help="Tokenizer directory; defaults to the artifact recorded in checkpoint metadata",
    )
    parser.add_argument(
        "--instruct",
        action="store_true",
        help="Wrap the prompt in the Cycle 2 '### Instruction/Input/Response' template",
    )
    parser.add_argument("--language", default="python", help="Fence language for --instruct input code")
    parser.add_argument("--input-code", default="", help="Code block for --instruct prompts")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--add-bos-token", action="store_true")
    return parser.parse_args()


def resolve_tokenizer(metadata: dict[str, Any]) -> tuple[Path, NyxoTokenizer]:
    """Find the tokenizer artifact that checkpoint metadata was saved with.

    The checkpoint does not store an artifact path, only its version and ID, so
    every candidate is loaded and checked against those recorded values.
    """

    version = metadata.get("tokenizer_version")
    artifact_id = metadata.get("tokenizer_artifact_id")
    vocab_size = metadata.get("tokenizer_vocab_size")
    if not version or not artifact_id or vocab_size is None:
        raise ValueError("Checkpoint metadata is missing tokenizer compatibility fields")

    matches: list[tuple[Path, NyxoTokenizer]] = []
    for config_path in sorted(TOKENIZER_SEARCH_ROOT.glob("*/config.json")):
        artifact_dir = config_path.parent
        tokenizer = NyxoTokenizer.from_pretrained(artifact_dir)
        if (
            tokenizer.config.version == version
            and tokenizer.vocab_size == vocab_size
            and tokenizer_artifact_id(tokenizer) == artifact_id
        ):
            matches.append((artifact_dir, tokenizer))

    if not matches:
        raise FileNotFoundError(
            f"No tokenizer under {TOKENIZER_SEARCH_ROOT} matches version {version!r}, "
            f"vocabulary {vocab_size}, and artifact ID {artifact_id}. "
            "Pass --tokenizer-artifact explicitly."
        )
    if len(matches) > 1:
        names = ", ".join(str(path) for path, _ in matches)
        raise ValueError(f"Multiple tokenizer artifacts match the checkpoint: {names}")
    return matches[0]


def build_instruction_prompt(instruction: str, language: str, code: str) -> str:
    return (
        "### Instruction:\n"
        f"{instruction}\n"
        "### Input:\n"
        f"```{language}\n"
        f"{code.rstrip()}\n"
        "```\n"
        "### Response:\n"
    )


def main() -> int:
    args = parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("Checkpoint is missing metadata")
    config = ModelConfig.from_dict(metadata["model_config"])

    if args.tokenizer_artifact is None:
        tokenizer_path, tokenizer = resolve_tokenizer(metadata)
        print(f"tokenizer: {tokenizer_path} ({tokenizer.config.version})", file=sys.stderr)
    else:
        tokenizer = NyxoTokenizer.from_pretrained(args.tokenizer_artifact)

    if args.device == "auto":
        device = torch.device(config.device if config.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was explicitly requested but unavailable")
    model = DecoderOnlyTransformer(config)
    load_checkpoint(args.checkpoint, model, tokenizer, map_location=device)
    model.to(device)

    prompt = args.prompt
    if args.instruct:
        prompt = build_instruction_prompt(args.prompt, args.language, args.input_code)

    print(generate_text(
        model,
        tokenizer,
        prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        repetition_penalty=args.repetition_penalty,
        add_bos_token=args.add_bos_token,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())