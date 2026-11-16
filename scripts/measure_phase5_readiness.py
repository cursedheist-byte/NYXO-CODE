"""Measure the current baseline and estimate Phase 5 scaling candidates.

This script performs one tiny baseline CUDA training step when CUDA is
available. It never constructs or trains the larger candidate models.
Candidate values are analytical estimates and are marked as such in the output.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import platform
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.model import DecoderOnlyTransformer, ModelConfig  # noqa: E402
from src.tokenizer import NyxoTokenizer  # noqa: E402


@dataclass(frozen=True)
class Candidate:
    target_parameters: int
    layers: int
    hidden_dim: int
    heads: int
    feed_forward_dim: int
    validation_vocab_parameters: int
    planning_vocab_parameters: int
    context_length: int
    fit_class: str


def parameter_count(
    *,
    layers: int,
    hidden_dim: int,
    feed_forward_dim: int,
    vocab_size: int,
    context_length: int,
    bias: bool = True,
    tied_embeddings: bool = True,
) -> int:
    token_and_position = vocab_size * hidden_dim + context_length * hidden_dim
    per_block = 4 * hidden_dim * hidden_dim + 2 * hidden_dim * feed_forward_dim
    if bias:
        per_block += 9 * hidden_dim + feed_forward_dim
    norms = layers * 4 * hidden_dim + 2 * hidden_dim
    output = 0 if tied_embeddings else vocab_size * hidden_dim
    return token_and_position + layers * per_block + norms + output


def _head_count(hidden_dim: int) -> int:
    preferred = max(1, hidden_dim // 64)
    divisors = [value for value in range(1, preferred + 1) if hidden_dim % value == 0]
    return divisors[-1]


def candidate_table(
    *,
    validation_vocab: int,
    planning_vocab: int,
    planning_context: int,
) -> list[dict[str, Any]]:
    """Return a deliberately conservative, manually shaped analytical ladder."""

    designs = [
        (1_000_000, 1, 64, 256),
        (5_000_000, 2, 128, 512),
        (10_000_000, 2, 256, 1024),
        (25_000_000, 6, 384, 1536),
        (50_000_000, 8, 512, 2048),
        (100_000_000, 24, 512, 2048),
        (300_000_000, 36, 768, 3072),
        (500_000_000, 48, 896, 3584),
        (1_000_000_000, 48, 1280, 5120),
    ]
    candidates: list[dict[str, Any]] = []
    for target, layers, hidden_dim, feed_forward_dim in designs:
        heads = _head_count(hidden_dim)
        validation_parameters = parameter_count(
            layers=layers,
            hidden_dim=hidden_dim,
            feed_forward_dim=feed_forward_dim,
            vocab_size=validation_vocab,
            context_length=256,
        )
        planning_parameters = parameter_count(
            layers=layers,
            hidden_dim=hidden_dim,
            feed_forward_dim=feed_forward_dim,
            vocab_size=planning_vocab,
            context_length=planning_context,
        )
        weight_fp32 = planning_parameters * 4
        weight_fp16 = planning_parameters * 2
        optimizer_training_state = planning_parameters * 16
        activation_estimate = layers * planning_context * hidden_dim * 12 * 2
        training_estimate = optimizer_training_state + activation_estimate
        kv_cache_estimate = layers * planning_context * hidden_dim * 2 * 2
        if training_estimate < 4 * 1024**3:
            fit_class = "candidate for measured pilot"
        elif training_estimate < 8 * 1024**3:
            fit_class = "conditional; batch/context and overhead constrained"
        elif training_estimate < 12 * 1024**3:
            fit_class = "high-risk; little memory margin"
        else:
            fit_class = "not feasible under this estimate on 12 GiB"
        candidates.append(
            {
                "target_parameters": target,
                "layers": layers,
                "hidden_dim": hidden_dim,
                "heads": heads,
                "feed_forward_dim": feed_forward_dim,
                "validation_vocab_parameters": validation_parameters,
                "planning_parameters": planning_parameters,
                "context_length": planning_context,
                "weight_fp32_bytes": weight_fp32,
                "weight_fp16_or_bf16_bytes": weight_fp16,
                "optimizer_training_state_bytes_estimate": optimizer_training_state,
                "activation_bytes_estimate": activation_estimate,
                "training_memory_bytes_estimate": training_estimate,
                "inference_weight_bytes_estimate": weight_fp16,
                "future_kv_cache_bytes_estimate_batch1_fp16": kv_cache_estimate,
                "approx_training_flops_per_token": 6 * planning_parameters,
                "approx_training_flops_for_1b_tokens": 6 * planning_parameters * 1_000_000_000,
                "fit_class": fit_class,
                "measurement_type": "analytical_estimate",
            }
        )
    return candidates


def _windows_memory() -> dict[str, int | None]:
    if platform.system() != "Windows":
        return {"ram_total_bytes": None, "ram_available_bytes": None}

    class MemoryStatus(ctypes.Structure):
        _fields_ = [
            ("length", ctypes.c_uint32),
            ("memory_load", ctypes.c_uint32),
            ("total_phys", ctypes.c_uint64),
            ("avail_phys", ctypes.c_uint64),
            ("total_page", ctypes.c_uint64),
            ("avail_page", ctypes.c_uint64),
            ("total_virtual", ctypes.c_uint64),
            ("avail_virtual", ctypes.c_uint64),
            ("avail_extended", ctypes.c_uint64),
        ]

    status = MemoryStatus()
    status.length = ctypes.sizeof(MemoryStatus)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return {
                "ram_total_bytes": int(status.total_phys),
                "ram_available_bytes": int(status.avail_phys),
            }
    except (AttributeError, OSError):
        pass
    return {"ram_total_bytes": None, "ram_available_bytes": None}


def _measure_baseline(tokenizer: NyxoTokenizer, config: ModelConfig) -> dict[str, Any]:
    model_init_start = time.perf_counter()
    model = DecoderOnlyTransformer(config)
    model_init_seconds = time.perf_counter() - model_init_start
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    texts = [
        "def add(a, b):\n    return a + b\n",
        "Mujhe Python में एक छोटा API बनाना है।",
    ]
    encoded = [tokenizer.encode(text, add_special_tokens=True) for text in texts]
    sequence_length = min(max(len(ids) for ids in encoded), config.max_sequence_length)
    pad_token_id = tokenizer.special_token_id("<pad>")
    input_ids = torch.full(
        (len(encoded), sequence_length), pad_token_id, dtype=torch.long, device=device
    )
    for row, ids in enumerate(encoded):
        input_ids[row, : min(len(ids), sequence_length)] = torch.tensor(
            ids[:sequence_length], dtype=torch.long, device=device
        )
    attention_mask = input_ids.ne(pad_token_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.eval()
    with torch.no_grad():
        model(input_ids, attention_mask=attention_mask)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_start = time.perf_counter()
    with torch.no_grad():
        output = model(input_ids, attention_mask=attention_mask)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - forward_start
    model.train()
    optimizer.zero_grad(set_to_none=True)
    train_start = time.perf_counter()
    train_output = model(
        input_ids,
        targets=input_ids,
        attention_mask=attention_mask,
    )
    assert train_output.loss is not None
    train_output.loss.backward()
    optimizer.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    train_seconds = time.perf_counter() - train_start
    measurement: dict[str, Any] = {
        "measurement_type": "measured",
        "device": str(device),
        "model_initialization_seconds": model_init_seconds,
        "forward_seconds": forward_seconds,
        "one_training_step_seconds": train_seconds,
        "batch_size": int(input_ids.shape[0]),
        "sequence_length": int(input_ids.shape[1]),
        "input_tokens": int(input_ids.numel()),
        "loss": float(train_output.loss.item()),
        "parameter_count": model.parameter_count(),
        "parameter_dtype": str(next(model.parameters()).dtype),
    }
    if device.type == "cuda":
        measurement.update(
            {
                "gpu_name": torch.cuda.get_device_name(device),
                "gpu_free_bytes_after_step": int(torch.cuda.mem_get_info(device)[0]),
                "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "gpu_peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            }
        )
    else:
        measurement.update(
            {
                "gpu_name": None,
                "gpu_free_bytes_after_step": None,
                "gpu_peak_allocated_bytes": None,
                "gpu_peak_reserved_bytes": None,
            }
        )
    return measurement


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "configs/model/phase5_readiness_measurements.json")
    parser.add_argument("--planning-vocab-size", type=int, default=32768)
    parser.add_argument("--planning-context-length", type=int, default=2048)
    args = parser.parse_args()

    tokenizer = NyxoTokenizer.from_pretrained(ROOT / "configs/tokenizer/phase2_byte_level_bpe_v0_1")
    config = ModelConfig.load(ROOT / "configs/model/phase3_reference.json").resolve(
        tokenizer.vocab_size, tokenizer.special_token_id("<pad>")
    )
    measurement = _measure_baseline(tokenizer, config)
    storage = shutil.disk_usage(ROOT)
    gpu = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None
    hardware = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "torch_cuda_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_compute_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        "gpu_total_bytes": int(gpu.total_memory) if gpu is not None else None,
        "gpu_free_bytes": int(torch.cuda.mem_get_info(0)[0]) if torch.cuda.is_available() else None,
        "disk_total_bytes": int(storage.total),
        "disk_free_bytes": int(storage.free),
        **_windows_memory(),
    }
    output = {
        "schema_version": 1,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baseline": {
            "model_config": config.to_dict(),
            "vocab_size": tokenizer.vocab_size,
            "tokenizer_version": tokenizer.config.version,
            "parameter_count": measurement["parameter_count"],
            "context_length": config.max_sequence_length,
        },
        "hardware": hardware,
        "baseline_measurement": measurement,
        "candidate_estimates": {
            "measurement_type": "analytical_estimate",
            "assumptions": {
                "validation_vocab_size": tokenizer.vocab_size,
                "planning_vocab_size": args.planning_vocab_size,
                "planning_context_length": args.planning_context_length,
                "architecture": "tied decoder-only Transformer with bias and FFN=4x hidden",
                "weight_bytes_per_parameter": {"fp32": 4, "fp16_or_bf16": 2},
                "training_state_bytes_per_parameter": 16,
                "activation_model": "heuristic; requires empirical benchmark before scaling",
            },
            "candidates": candidate_table(
                validation_vocab=tokenizer.vocab_size,
                planning_vocab=args.planning_vocab_size,
                planning_context=args.planning_context_length,
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
