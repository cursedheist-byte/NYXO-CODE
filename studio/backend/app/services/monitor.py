"""Runtime hardware detection for live monitoring and safety thresholds."""

from __future__ import annotations

import shutil
from datetime import datetime, timezone
from typing import Any

import psutil

from ..config import get_settings

try:
    import pynvml
except ImportError:  # pragma: no cover - optional dependency
    pynvml = None

try:
    import torch
except ImportError:  # pragma: no cover - torch is provided by NYXO-CODE
    torch = None

_GPU_HANDLE = None
_NVML_READY = False
_CPU_PRIMED = False


def _init_nvml() -> None:
    global _GPU_HANDLE, _NVML_READY
    if _NVML_READY or pynvml is None:
        return
    try:
        pynvml.nvmlInit()
        _GPU_HANDLE = pynvml.nvmlDeviceGetHandleByIndex(0)
        _NVML_READY = True
    except Exception:  # noqa: BLE001 - NVML failures are non-fatal
        _GPU_HANDLE = None
        _NVML_READY = False


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _gpu_info() -> dict[str, Any]:
    _init_nvml()
    info: dict[str, Any] = {
        "available": False,
        "name": None,
        "utilization_percent": None,
        "memory_total_mb": None,
        "memory_used_mb": None,
        "memory_free_mb": None,
        "memory_percent": None,
        "temperature_c": None,
        "source": None,
    }
    if _NVML_READY and _GPU_HANDLE is not None:
        try:
            memory = pynvml.nvmlDeviceGetMemoryInfo(_GPU_HANDLE)
            utilization = pynvml.nvmlDeviceGetUtilizationRates(_GPU_HANDLE)
            temperature = None
            try:
                temperature = pynvml.nvmlDeviceGetTemperature(_GPU_HANDLE, pynvml.NVML_TEMPERATURE_GPU)
            except Exception:  # noqa: BLE001
                temperature = None
            total = int(memory.total) // (1024 * 1024)
            used = int(memory.used) // (1024 * 1024)
            info.update(
                {
                    "available": True,
                    "name": _decode(pynvml.nvmlDeviceGetName(_GPU_HANDLE)),
                    "utilization_percent": float(utilization.gpu),
                    "memory_total_mb": total,
                    "memory_used_mb": used,
                    "memory_free_mb": max(total - used, 0),
                    "memory_percent": (used / total * 100.0) if total else None,
                    "temperature_c": float(temperature) if temperature is not None else None,
                    "source": "nvml",
                }
            )
            return info
        except Exception:  # noqa: BLE001
            pass
    if torch is not None and torch.cuda.is_available():
        try:
            free, total = torch.cuda.mem_get_info(0)
            used = total - free
            info.update(
                {
                    "available": True,
                    "name": torch.cuda.get_device_name(0),
                    "memory_total_mb": int(total) // (1024 * 1024),
                    "memory_used_mb": int(used) // (1024 * 1024),
                    "memory_free_mb": int(free) // (1024 * 1024),
                    "memory_percent": (used / total * 100.0) if total else None,
                    "source": "torch",
                }
            )
        except Exception:  # noqa: BLE001
            pass
    return info


def hardware_snapshot() -> dict[str, Any]:
    global _CPU_PRIMED
    settings = get_settings()
    if not _CPU_PRIMED:
        psutil.cpu_percent(interval=None)
        _CPU_PRIMED = True
    memory = psutil.virtual_memory()
    disk = shutil.disk_usage(settings.workspace_dir)
    gpu = _gpu_info()
    vram_percent = gpu.get("memory_percent")
    ram_percent = float(memory.percent)
    disk_free_gb = disk.free / (1024**3)
    reasons: list[str] = []
    if settings.training.stop_on_resource_threshold:
        if vram_percent is not None and vram_percent >= settings.limits.vram_stop_percent:
            reasons.append(
                f"VRAM usage {vram_percent:.1f}% reached the {settings.limits.vram_stop_percent:.1f}% stop threshold"
            )
        if ram_percent >= settings.limits.ram_stop_percent:
            reasons.append(
                f"RAM usage {ram_percent:.1f}% reached the {settings.limits.ram_stop_percent:.1f}% stop threshold"
            )
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "gpu": gpu,
        "cpu": {
            "logical_cores": psutil.cpu_count(logical=True),
            "physical_cores": psutil.cpu_count(logical=False),
            "utilization_percent": float(psutil.cpu_percent(interval=None)),
            "load_average": list(psutil.getloadavg()) if hasattr(psutil, "getloadavg") else None,
        },
        "ram": {
            "total_mb": int(memory.total) // (1024 * 1024),
            "used_mb": int(memory.used) // (1024 * 1024),
            "available_mb": int(memory.available) // (1024 * 1024),
            "percent": ram_percent,
            "threshold_percent": settings.limits.ram_stop_percent,
        },
        "disk": {
            "workspace_path": str(settings.workspace_dir),
            "total_gb": round(disk.total / (1024**3), 2),
            "used_gb": round(disk.used / (1024**3), 2),
            "free_gb": round(disk_free_gb, 2),
            "minimum_free_gb": settings.limits.min_free_disk_gb,
        },
        "thresholds": {
            "vram_stop_percent": settings.limits.vram_stop_percent,
            "ram_stop_percent": settings.limits.ram_stop_percent,
            "min_free_disk_gb": settings.limits.min_free_disk_gb,
        },
        "safety": {
            "safe": not reasons and disk_free_gb >= settings.limits.min_free_disk_gb,
            "reasons": reasons
            + (
                [f"Free disk {disk_free_gb:.1f} GB is below the {settings.limits.min_free_disk_gb:.1f} GB floor"]
                if disk_free_gb < settings.limits.min_free_disk_gb
                else []
            ),
        },
    }