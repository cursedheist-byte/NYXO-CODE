"""Lightweight JSONL training telemetry with CUDA-independent fallbacks."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import time
from pathlib import Path
from typing import Any

import torch


def _available_memory_bytes() -> int | None:
    if platform.system() == "Windows":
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
                return int(status.avail_phys)
        except (AttributeError, OSError):
            return None
    return None


def _cpu_measurement() -> float | None:
    if hasattr(os, "getloadavg"):
        try:
            return float(os.getloadavg()[0])
        except OSError:
            return None
    return None


class TrainingTelemetry:
    def __init__(self, run_dir: str | Path, *, terminal_logging: bool = True) -> None:
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.events_path = self.run_dir / "events.jsonl"
        self.terminal_logging = terminal_logging
        self.started = time.perf_counter()

    def _append(self, path: Path, event: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")

    def _hardware(self) -> dict[str, Any]:
        cuda_available = bool(torch.cuda.is_available())
        gpu_name = None
        gpu_allocated = None
        gpu_peak = None
        if cuda_available:
            device = torch.cuda.current_device()
            gpu_name = torch.cuda.get_device_name(device)
            gpu_allocated = int(torch.cuda.memory_allocated(device))
            gpu_peak = int(torch.cuda.max_memory_allocated(device))
        return {
            "cuda_available": cuda_available,
            "gpu_name": gpu_name,
            "gpu_memory_allocated_bytes": gpu_allocated,
            "gpu_peak_memory_bytes": gpu_peak,
            "ram_available_bytes": _available_memory_bytes(),
            "cpu_load_1m": _cpu_measurement(),
        }

    def record_step(
        self,
        *,
        epoch: int,
        step: int,
        train_loss: float,
        learning_rate: float,
        batch_size: int,
        tokens_processed: int,
        validation_loss: float | None = None,
    ) -> dict[str, Any]:
        elapsed = time.perf_counter() - self.started
        event = {
            "event": "step",
            "timestamp": time.time(),
            "epoch": epoch,
            "step": step,
            "train_loss": train_loss,
            "validation_loss": validation_loss,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "tokens_processed": tokens_processed,
            "throughput_tokens_per_second": tokens_processed / elapsed if elapsed > 0 else None,
            "elapsed_seconds": elapsed,
            **self._hardware(),
        }
        self._append(self.metrics_path, event)
        if self.terminal_logging:
            print(
                f"[phase4] epoch={epoch} step={step} loss={train_loss:.4f} "
                f"lr={learning_rate:.3g} tokens/s={event['throughput_tokens_per_second'] or 0:.1f}"
            )
        return event

    def record_event(self, event: str, **values: Any) -> None:
        self._append(
            self.events_path,
            {"event": event, "timestamp": time.time(), **values},
        )

    def record_checkpoint(self, path: str | Path, step: int) -> None:
        self.record_event("checkpoint_saved", path=str(path), step=step)

    def record_error(self, error: BaseException, *, context: str) -> None:
        self.record_event("error", context=context, error_type=type(error).__name__, message=str(error))
